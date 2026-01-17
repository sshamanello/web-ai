"""Orchestrates observation, planning, and tool execution for the agent."""

from __future__ import annotations

import time
from typing import List, Optional

from ..agent.context import AgentContextBuilder
from ..agent.critic import AgentCritic
from ..agent.history import ActionEntry, AgentHistory
from ..agent.sub_agents import ExtractionSubAgent
from ..agent.state import AgentState
from ..browser.observe import observe
from ..config.settings import MAX_AGENT_STEPS, ObservationLimits
from ..llm.client import LLMClient
from ..tools.registry import ToolContext, registry
from ..tools.schemas import Click, Done, ExtractVisibleText, Press, Type
from ..utils.logging import log_action, log_decision, log_error, log_info, log_step


class WebAIAgent:
    """Autonomous browser controller coordinated with an LLM."""

    def __init__(
        self,
        session,
        llm_client: LLMClient,
        max_steps: int = MAX_AGENT_STEPS,
        limits: ObservationLimits = ObservationLimits(),
        step_screenshots: bool = True,
        judge_history: bool = False,
    ) -> None:
        self.session = session
        self.llm_client = llm_client
        self.context_builder = AgentContextBuilder(limits)
        self.critic = AgentCritic(llm_client)
        self.extractor = ExtractionSubAgent(llm_client)
        self.max_steps = max_steps
        self.step_screenshots = step_screenshots
        self.judge_history = judge_history

    def run(
        self,
        task: str,
        cancel_check=None,
        pause_handler=None,
        resume_wait=None,
        step_callback=None,
        assistant_request_handler=None,
        assistant_response_wait=None,
    ) -> AgentHistory:
        state = AgentState(task=task)
        history = AgentHistory()
        current_goal = task
        if not getattr(self.session, "page", None):
            log_error("Browser session has no active page.")
            return history
        observation = observe(self.session.page, take_screenshot=self.step_screenshots)
        log_info(
            f"Captured observation {observation.url} with {len(observation.elements)} elements"
        )
        observation = self._handle_manual_checkpoint(
            state, observation, cancel_check, pause_handler, resume_wait
        )
        self._watch_about_blank(state, observation)
        diff = state.compute_diff(observation)
        state.update_observation(observation, diff)
        last_action_desc: Optional[str] = None

        for step in range(self.max_steps):
            if cancel_check and cancel_check():
                log_info("Cancel requested; ending run.")
                return history
            log_step(step, current_goal)
            context_text = self.context_builder.build_context(
                state, current_goal, observation, diff, step
            )
            try:
                decision = self.llm_client.decide_next_actions(
                    context_text, registry.tool_names()
                )
            except Exception as exc:  # noqa: BLE001
                log_error(f"Planner failed: {exc}")
                history.add_step(
                    current_goal,
                    observation.url,
                    step,
                    [],
                    error=f"planner_error: {exc}",
                    screenshot_path=str(observation.screenshot_path) if observation.screenshot_path else None,
                )
                return history
            decision = self._maybe_finalize_after_repeat_extraction(
                decision, state, diff
            )
            if decision.next_goal:
                current_goal = decision.next_goal
            if decision.plan:
                state.last_plan = decision.plan[:2]
            for memory_line in decision.memory_updates:
                state.add_memory_line(memory_line)
            log_decision(
                current_goal,
                [type(action).__name__ for action in decision.actions],
                decision.memory_updates,
            )
            if decision.plan:
                log_info(f"Plan: {', '.join(state.last_plan or [])}")
            action_entries: List[ActionEntry] = []
            done_action_executed = False
            for action in decision.actions:
                if cancel_check and cancel_check():
                    log_info("Cancel requested; stopping actions.")
                    return history
                if type(action).__name__ == "AskUser":
                    question = getattr(action, "question", "")
                    if assistant_request_handler:
                        assistant_request_handler(question or "Please provide input.")
                    if pause_handler:
                        pause_handler("User input required")
                    log_info(f"Awaiting user input: {question}")
                    response = None
                    if assistant_response_wait:
                        response = assistant_response_wait(timeout=3600.0)
                    if response:
                        state.add_memory_line(f"User response: {response}")
                        state.record_action("AskUser", f"User responded: {response}")
                        action_entries.append(
                            ActionEntry(
                                name="AskUser",
                                result=f"User responded: {response}",
                                success=True,
                                details={"question": question, "response": response},
                            )
                        )
                    else:
                        state.record_action("AskUser", "No response received")
                        action_entries.append(
                            ActionEntry(
                                name="AskUser",
                                result="No response received",
                                success=False,
                                details={"question": question},
                            )
                        )
                    continue
                security_reason = self._security_reason(action, observation)
                if security_reason:
                    if not self._await_user_confirmation(
                        security_reason,
                        cancel_check=cancel_check,
                        pause_handler=pause_handler,
                        resume_wait=resume_wait,
                    ):
                        return history
                action_desc = type(action).__name__
                tool_result = registry.execute(
                    action, ToolContext(self.session, observation)
                )
                state.record_action(action_desc, tool_result.message)
                log_action(action_desc, tool_result.message)
                action_entries.append(
                    ActionEntry(
                        name=action_desc,
                        result=tool_result.message,
                        success=tool_result.success,
                        details=tool_result.data,
                    )
                )
                last_action_desc = action_desc
                if isinstance(action, ExtractVisibleText) and tool_result.success:
                    text = (tool_result.data or {}).get("text") or ""
                    summary = self._summarize_extracted_text(text, state.task)
                    if summary:
                        state.add_memory_line(f"Extracted summary: {summary}")
                        state.last_extracted_summary = summary
                    elif text:
                        fallback = text.strip().replace("\n", " ")
                        fallback = fallback[:600]
                        state.last_extracted_summary = fallback
                if action_desc == Done.__name__:
                    log_info("Done action executed; concluding current run")
                    done_action_executed = True
                    break
                if not tool_result.success:
                    break
            post_observation = observe(self.session.page, take_screenshot=self.step_screenshots)
            log_info(
                f"Post-action observation {post_observation.url} with {len(post_observation.elements)} elems"
            )
            post_observation = self._handle_manual_checkpoint(
                state, post_observation, cancel_check, pause_handler, resume_wait
            )
            self._watch_about_blank(state, post_observation)
            post_diff = state.compute_diff(post_observation)
            feedback = self.critic.review(state, post_observation, post_diff, context_text)
            history.add_step(
                current_goal,
                post_observation.url,
                step,
                action_entries,
                screenshot_path=str(post_observation.screenshot_path)
                if post_observation.screenshot_path
                else None,
            )
            if step_callback:
                step_payload = {
                    "step": step,
                    "goal": current_goal,
                    "url": post_observation.url,
                    "actions": [
                        {
                            "name": entry.name,
                            "result": entry.result,
                            "success": entry.success,
                        }
                        for entry in action_entries
                    ],
                    "screenshot_url": (
                        f"/artifacts/screenshots/{post_observation.screenshot_path.name}"
                        if post_observation.screenshot_path
                        else None
                    ),
                }
                step_callback(step_payload)
            state.update_observation(post_observation, post_diff)
            observation = post_observation
            diff = post_diff
            # Always ask the judge whether the task is done (browser-use style evaluation)
            judge_context = self.context_builder.build_context(
                state, current_goal, observation, diff, step + 1
            )
            try:
                completion_judge = self.llm_client.judge_step(judge_context)
            except Exception as exc:  # noqa: BLE001
                log_error(f"Judge failed: {exc}")
                history.add_step(
                    current_goal,
                    observation.url,
                    step,
                    action_entries,
                    error=f"judge_error: {exc}",
                    screenshot_path=str(observation.screenshot_path) if observation.screenshot_path else None,
                )
                completion_judge = None
            if completion_judge and completion_judge.is_done:
                history.mark_done(completion_judge.done_result or "Task completed.")
                log_info("Judge marked task as done.")
                return self._finalize_history(history, state.task)
            if feedback.judge_decision:
                judge = feedback.judge_decision
                if judge.suggestion_goal:
                    current_goal = judge.suggestion_goal
                state.add_memory_line(judge.summary or "Judge suggested a new direction")
                for mem_action in judge.suggestion_actions:
                    memo_desc = type(mem_action).__name__
                    state.record_action(memo_desc, "Judge suggested this action")
            if feedback.ask_user:
                clarification = self._ask_user_for_clarification()
                if clarification:
                    state.add_memory_line(f"User clarified: {clarification}")
                    current_goal = clarification
            if done_action_executed:
                log_info("Ending this agent run after Done action.")
                return self._finalize_history(history, state.task)
        log_info("Reached maximum steps without finishing the task")
        if not history.done:
            if state.captcha_detected:
                history.mark_done("CAPTCHA detected; please solve it and resume the task.")
            elif state.last_extracted_summary:
                history.mark_done(f"Partial result (may be incomplete): {state.last_extracted_summary}")
        return self._finalize_history(history, state.task)

    def _handle_manual_checkpoint(
        self,
        state: AgentState,
        observation,
        cancel_check=None,
        pause_handler=None,
        resume_wait=None,
    ):
        reason = self._checkpoint_reason(observation)
        if not reason:
            return observation
        log_info(f"Manual checkpoint required: {reason}")
        if "captcha" in reason.lower():
            state.captcha_detected = True
        if pause_handler:
            pause_handler(reason)
        last_notice = time.monotonic()
        while True:
            if cancel_check and cancel_check():
                log_info("Cancel requested while waiting for manual checkpoint.")
                return observation
            if resume_wait and resume_wait(timeout=1.0):
                break
            time.sleep(1.0)
            now = time.monotonic()
            if now - last_notice > 10:
                log_info("Waiting for manual step to complete...")
                last_notice = now
        refreshed = observe(self.session.page)
        if "captcha" in reason.lower():
            self._try_click_continue(refreshed, state)
        return refreshed

    def _checkpoint_reason(self, observation) -> Optional[str]:
        if self._looks_like_captcha(observation):
            return "CAPTCHA detected"
        if self._looks_like_login(observation):
            return "Login/verification step detected"
        if self._looks_like_2fa(observation):
            return "2FA/verification code detected"
        return None

    def _looks_like_captcha(self, observation) -> bool:
        url = (observation.url or "").lower()
        title = (observation.title or "").lower()
        keywords = (
            "captcha",
            "recaptcha",
            "are you human",
            "verify",
            "robot",
            "i'm not a robot",
            "подтвердите",
            "капча",
            "не робот",
        )
        if any(word in url for word in ("captcha", "recaptcha", "sorry", "validate")):
            return True
        if any(k in title for k in keywords):
            return True
        for elem in observation.elements:
            name = (elem.name or "").lower()
            role = (elem.role or "").lower()
            if any(k in name for k in keywords):
                return True
            if "captcha" in role:
                return True
        return False

    def _looks_like_login(self, observation) -> bool:
        url = (observation.url or "").lower()
        title = (observation.title or "").lower()
        if any(token in url for token in ("login", "signin", "auth", "account", "password")):
            return True
        if any(token in title for token in ("sign in", "log in", "login", "войти", "авторизац")):
            return True
        for elem in observation.elements:
            name = (elem.name or "").lower()
            role = (elem.role or "").lower()
            if role in ("textbox", "input", "combobox") and any(
                token in name for token in ("email", "e-mail", "почта", "логин", "username", "user")
            ):
                return True
            if any(token in name for token in ("password", "пароль")):
                return True
        return False

    def _looks_like_2fa(self, observation) -> bool:
        url = (observation.url or "").lower()
        title = (observation.title or "").lower()
        if any(token in url for token in ("2fa", "two-factor", "otp", "challenge")):
            return True
        if any(token in title for token in ("2fa", "two-factor", "verification", "подтверд")):
            if any(token in url for token in ("login", "signin", "auth", "account", "password", "verify")):
                return True
        for elem in observation.elements:
            name = (elem.name or "").lower()
            role = (elem.role or "").lower()
            if role not in ("textbox", "input"):
                continue
            if any(token in name for token in ("otp", "code", "sms", "verification", "код", "смс")):
                return True
        return False

    def _try_click_continue(self, observation, state: AgentState) -> None:
        continue_tokens = (
            "continue",
            "proceed",
            "next",
            "submit",
            "verify",
            "продолжить",
            "дальше",
        )
        candidate = None
        for elem in observation.elements:
            name = (elem.name or "").lower()
            role = (elem.role or "").lower()
            if role in ("button", "link") and any(tok in name for tok in continue_tokens):
                candidate = elem
                break
        if not candidate:
            return
        result = registry.execute(
            Click(index=candidate.index),
            ToolContext(self.session, observation),
        )
        state.record_action("Click", result.message)
        log_action("Click", result.message)

    def _security_reason(self, action, observation) -> Optional[str]:
        keywords = (
            "delete",
            "remove",
            "trash",
            "pay",
            "checkout",
            "purchase",
            "order",
            "subscribe",
            "confirm",
            "send",
            "transfer",
            "withdraw",
            "close account",
            "удал",
            "оплат",
            "заказ",
            "подпис",
            "подтверд",
            "отправ",
            "перевод",
            "списан",
            "закрыт",
        )
        if isinstance(action, Click) and action.index is not None:
            elem = observation.element_by_index(action.index)
            if elem:
                name = (elem.name or "").lower()
                if any(k in name for k in keywords):
                    return f"Security confirmation required: Click '{elem.name}'"
        if isinstance(action, Type):
            elem = observation.element_by_index(action.index) if action.index is not None else None
            name = (elem.name or "").lower() if elem else ""
            if any(k in name for k in ("password", "пароль", "card", "cvv", "otp", "код")):
                return "Security confirmation required: Typing sensitive data"
        return None

    def _await_user_confirmation(
        self,
        reason: str,
        cancel_check=None,
        pause_handler=None,
        resume_wait=None,
    ) -> bool:
        log_info(reason)
        if pause_handler:
            pause_handler(reason)
        last_notice = time.monotonic()
        while True:
            if cancel_check and cancel_check():
                log_info("Cancel requested while waiting for confirmation.")
                return False
            if resume_wait and resume_wait(timeout=1.0):
                return True
            time.sleep(1.0)
            now = time.monotonic()
            if now - last_notice > 10:
                log_info("Waiting for user confirmation...")
                last_notice = now
        return True

    def _summarize_extracted_text(self, text: str, task: str) -> Optional[str]:
        snippet = text.strip()
        if not snippet:
            return None
        snippet = snippet[:1200]
        try:
            result = self.extractor.summarize(snippet, task)
            if result.success:
                return (result.data or {}).get("summary")
        except Exception as exc:  # noqa: BLE001
            log_error(f"Extractor sub-agent failed: {exc}")
        return None

    def _maybe_finalize_after_repeat_extraction(self, decision, state: AgentState, diff) -> object:
        if not decision.actions:
            return decision
        only_extract = all(type(action).__name__ == "ExtractVisibleText" for action in decision.actions)
        if not only_extract:
            return decision
        if len(state.action_history) < 1:
            return decision
        last_action = state.action_history[-1][0]
        tiny_diff = diff and (len(diff.added) + len(diff.removed) + len(diff.changed) <= 2)
        if last_action != "ExtractVisibleText" or not tiny_diff:
            return decision
        summary = next((line for line in reversed(state.memory_lines) if line.startswith("Extracted summary: ")), None)
        if not summary:
            return decision
        result_text = summary.replace("Extracted summary: ", "").strip()
        if not result_text:
            return decision
        decision.actions = [Done(result=result_text)]
        decision.next_goal = "Finalize extracted answer"
        return decision

    def _watch_about_blank(self, state: AgentState, observation) -> None:
        if observation.url == "about:blank":
            state.about_blank_steps += 1
        else:
            state.about_blank_steps = 0
        if state.about_blank_steps >= 2:
            state.add_memory_line(
                "Still on about:blank; pick a relevant Goto to start the task."
            )
            log_info("About:blank watchdog triggered (suggesting explicit navigation).")

    def _finalize_history(self, history: AgentHistory, task: str) -> AgentHistory:
        if not self.judge_history:
            return history
        steps = []
        for step in history.steps:
            action_lines = ", ".join(
                f"{action.name}({action.result})" for action in step.actions
            )
            steps.append(f"Step {step.step_index}: {step.goal} | {step.url} | {action_lines}")
        try:
            result = self.llm_client.judge_trajectory(
                task=task,
                final_result=history.final_result() or "",
                steps=steps,
                screenshot_paths=history.screenshots(),
            )
            verdict = bool(result.get("verdict", False))
            reason = str(result.get("reason", "")).strip()
            history.set_judge_result(
                verdict,
                reason,
                failure_reason=str(result.get("failure_reason", "")).strip() or None,
                impossible=bool(result.get("impossible_task", False)),
                reached_captcha=bool(result.get("reached_captcha", False)),
            )
            log_info(f"History judge verdict: {verdict}. {reason}")
        except Exception as exc:  # noqa: BLE001
            log_error(f"History judge failed: {exc}")
        return history

    def _ask_user_for_clarification(self) -> Optional[str]:
        try:
            clarification = input(
                "Agent is stuck. Provide clarification or press Enter to continue: "
            )
            return clarification.strip() or None
        except EOFError:
            return None
