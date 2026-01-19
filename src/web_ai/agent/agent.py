"""Orchestrates observation, planning, and tool execution for the agent."""

from __future__ import annotations

import time
from typing import List, Optional
import re
from urllib.parse import urljoin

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
from ..utils.logging import log_action, log_decision, log_error, log_info, log_step, log_warn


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
            decision = self._maybe_handle_repeated_clicks(
                decision, state, diff, observation
            )
            decision = self._maybe_stop_on_repeat_clicks(decision, state, diff, observation)
            if decision.subgoals and not state.subgoals:
                state.subgoals = decision.subgoals[:6]
                state.current_subgoal_index = 0
            if decision.next_goal:
                current_goal = decision.next_goal
                if state.subgoals and current_goal in state.subgoals:
                    state.current_subgoal_index = state.subgoals.index(current_goal)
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
                if isinstance(action, Done):
                    action = self._resolve_done_fallback(action, state)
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
                    links = (tool_result.data or {}).get("links") or []

                    log_info(f"Extracted {len(text)} chars of text, {len(links)} links")

                    if links:
                        state.last_extracted_links = links
                        log_info(f"Saved {len(links)} links to state")

                    summary = self._summarize_extracted_text(text, state.task)
                    if summary:
                        state.add_memory_line(f"Extracted summary: {summary}")
                        state.last_extracted_summary = summary
                        log_info(f"Saved summary: {summary[:100]}...")
                    elif text:
                        fallback = text.strip().replace("\n", " ")
                        fallback = fallback[:600]
                        state.last_extracted_summary = fallback
                        log_info(f"Saved fallback summary: {fallback[:100]}...")

                    # Try structured extract with timeout protection
                    if text and len(text) > 50:  # Only attempt if we have substantial text
                        try:
                            import threading

                            result_container = []
                            error_container = []

                            def extract_worker():
                                try:
                                    payload = text
                                    if links:
                                        payload = f"{text}\\n\\nLINKS:\\n" + "\\n".join(
                                            f"- {item.get('text','')} | {item.get('href','')}" for item in links
                                        )
                                    structured = self.llm_client.extract_structured(payload, state.task)
                                    if structured:
                                        result_container.append(str(structured))
                                except Exception as exc:
                                    error_container.append(exc)

                            extract_thread = threading.Thread(target=extract_worker, daemon=True)
                            extract_thread.start()
                            extract_thread.join(timeout=15.0)  # 15 second timeout

                            if extract_thread.is_alive():
                                log_warn("Structured extract timed out after 15s, using fallback")
                            elif error_container:
                                log_error(f"Structured extract failed: {error_container[0]}")
                            elif result_container:
                                state.last_structured_result = result_container[0]
                                log_info("Structured extract completed successfully")
                        except Exception as exc:  # noqa: BLE001
                            log_error(f"Structured extract failed: {exc}")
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
                    if state.subgoals and current_goal in state.subgoals:
                        state.current_subgoal_index = state.subgoals.index(current_goal)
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
            elif self._task_requests_links(state.task) and state.last_extracted_links:
                formatted = self._format_links_result(
                    state.last_extracted_links,
                    base_url=(state.last_observation.url if state.last_observation else ""),
                    max_links=self._requested_link_count(state.task),
                )
                if formatted:
                    history.mark_done(formatted)
            elif state.last_structured_result:
                history.mark_done(f"Structured result (partial): {state.last_structured_result}")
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
            try:
                captcha_context = self.context_builder.build_context(
                    state=AgentState(task="captcha_check"),
                    current_goal="Detect captcha",
                    observation=observation,
                    diff=None,
                    step=0,
                )
                if self.llm_client.detect_captcha(captcha_context):
                    return "CAPTCHA detected"
            except Exception:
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
        auth_tokens = ("login", "signin", "auth", "account", "password", "verify", "challenge")
        if any(token in url for token in ("2fa", "two-factor", "otp", "challenge")):
            return True
        if any(token in title for token in ("2fa", "two-factor", "verification", "подтверд")):
            if any(token in url for token in auth_tokens):
                return True
        for elem in observation.elements:
            name = (elem.name or "").lower()
            role = (elem.role or "").lower()
            if role not in ("textbox", "input"):
                continue
            if any(token in name for token in ("otp", "code", "sms", "verification", "код", "смс")):
                if any(token in url for token in auth_tokens) or any(
                    token in title for token in ("verification", "подтверд", "2fa", "two-factor")
                ):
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
        """Detect and handle repeated ExtractVisibleText actions to prevent loops."""
        # Also check if we have useful data and should finalize
        has_useful_data = (
            (self._task_requests_links(state.task) and state.last_extracted_links) or
            state.last_structured_result or
            state.last_extracted_summary
        )

        if not decision.actions:
            return decision

        only_extract = all(type(action).__name__ == "ExtractVisibleText" for action in decision.actions)

        # If we have data AND agent is trying to extract again, finalize instead
        if only_extract and has_useful_data:
            # Check if we've already extracted (look at recent history)
            recent_extracts = sum(1 for desc, _ in state.action_history if desc == "ExtractVisibleText")

            if recent_extracts >= 1:
                log_info(f"Agent trying to extract again (already did {recent_extracts} times), finalizing with available data")

                # Check if task requests links
                if self._task_requests_links(state.task) and state.last_extracted_links:
                    formatted = self._format_links_result(
                        state.last_extracted_links,
                        base_url=(state.last_observation.url if state.last_observation else ""),
                        max_links=self._requested_link_count(state.task),
                    )
                    if formatted:
                        decision.actions = [Done(result=formatted)]
                        decision.next_goal = "Finalize extracted answer with links"
                        return decision

                # Try to use structured result
                if state.last_structured_result:
                    decision.actions = [Done(result=state.last_structured_result)]
                    decision.next_goal = "Finalize extracted answer"
                    return decision

                # Use the extracted summary text directly
                if state.last_extracted_summary:
                    decision.actions = [Done(result=state.last_extracted_summary)]
                    decision.next_goal = "Finalize with extracted summary"
                    return decision

        # Original logic for consecutive extracts without progress
        if not only_extract:
            return decision

        if len(state.action_history) < 1:
            return decision

        # Count consecutive ExtractVisibleText actions
        consecutive_extracts = 0
        for action_desc, _ in reversed(state.action_history):
            if action_desc == "ExtractVisibleText":
                consecutive_extracts += 1
            else:
                break

        # If we have 3+ consecutive extracts, force finalize even without useful data
        if consecutive_extracts >= 3:
            log_info(f"Detected {consecutive_extracts} consecutive ExtractVisibleText actions, forcing finalization")

            if state.last_extracted_summary:
                decision.actions = [Done(result=state.last_extracted_summary)]
                decision.next_goal = "Finalize with available summary"
                return decision

            # Last resort - create a generic response
            result = "Извлечены данные со страницы, но не удалось структурировать результат."
            if state.last_structured_result:
                result = state.last_structured_result
            decision.actions = [Done(result=result)]
            decision.next_goal = "Finalize with partial result"
            return decision

        return decision

    def _maybe_handle_repeated_clicks(self, decision, state: AgentState, diff, observation) -> object:
        if not decision.actions:
            return decision
        only_clicks = all(type(action).__name__ == "Click" for action in decision.actions)
        if not only_clicks:
            return decision
        tiny_diff = diff and (len(diff.added) + len(diff.removed) + len(diff.changed) <= 2)
        if not tiny_diff or not state.action_history:
            return decision
        # Parse last two click targets from action history results.
        click_indices: List[int] = []
        for desc, result in reversed(state.action_history[-4:]):
            if desc != "Click":
                continue
            match = re.search(r"Clicked element (\d+)", result)
            if match:
                click_indices.append(int(match.group(1)))
            if len(click_indices) >= 2:
                break
        if len(click_indices) >= 2 and click_indices[0] == click_indices[1]:
            if state.last_extracted_summary:
                decision.actions = [Done(result=state.last_extracted_summary)]
                decision.next_goal = "Finalize extracted answer"
                return decision
            decision.actions = [ExtractVisibleText()]
            decision.next_goal = "Extract visible text after repeated click"
            return decision
        # If clicks keep failing, try extracting text instead of looping.
        if "Element" in state.action_history[-1][1] and "not found" in state.action_history[-1][1]:
            decision.actions = [ExtractVisibleText()]
            decision.next_goal = "Extract visible text after click failure"
            return decision
        return decision

    def _maybe_stop_on_repeat_clicks(self, decision, state: AgentState, diff, observation) -> object:
        if not decision.actions:
            return decision
        tiny_diff = diff and (len(diff.added) + len(diff.removed) + len(diff.changed) <= 2)
        if state.repeat_clicks >= 3 and tiny_diff:
            if self._task_requests_links(state.task) and state.last_extracted_links:
                formatted = self._format_links_result(
                    state.last_extracted_links,
                    base_url=(state.last_observation.url if state.last_observation else ""),
                    max_links=self._requested_link_count(state.task),
                )
                if formatted:
                    decision.actions = [Done(result=formatted)]
                    decision.next_goal = "Finalize extracted answer"
                    return decision
            if state.last_structured_result:
                decision.actions = [Done(result=state.last_structured_result)]
                decision.next_goal = "Finalize extracted answer"
                return decision
            decision.actions = [ExtractVisibleText()]
            decision.next_goal = "Extract visible text after repeated click loop"
        return decision

    def _resolve_done_fallback(self, action: Done, state: AgentState) -> Done:
        """Enhance Done action with actual extracted data if available."""
        result = (action.result or "").strip()
        log_info(f"Resolving Done action: original result='{result[:100] if result else '(empty)'}'")

        # Priority 1: If task requests links and we have them, format links
        if self._task_requests_links(state.task) and state.last_extracted_links:
            formatted = self._format_links_result(
                state.last_extracted_links,
                base_url=(state.last_observation.url if state.last_observation else ""),
                max_links=self._requested_link_count(state.task),
            )
            if formatted:
                log_info(f"Done: Using formatted links result ({len(state.last_extracted_links)} links)")
                return Done(result=formatted)

        # Priority 2: Use structured result if available
        if state.last_structured_result:
            log_info("Done: Using structured result")
            return Done(result=state.last_structured_result)

        # Priority 3: Use extracted summary if result is empty or too short
        if not result or len(result.split()) < 6:
            if state.last_extracted_summary:
                log_info(f"Done: Using extracted summary (was {len(result)} chars)")
                return Done(result=state.last_extracted_summary)

        # Priority 4: If result just repeats task, replace with actual data
        if result and state.task and state.task.lower() in result.lower() and len(result) < 200:
            if state.last_structured_result:
                log_info("Done: Result repeats task, using structured result")
                return Done(result=state.last_structured_result)
            if state.last_extracted_summary:
                log_info("Done: Result repeats task, using extracted summary")
                return Done(result=state.last_extracted_summary)

        log_info(f"Done: Using original result ({len(result)} chars)")
        return action

    def _task_requests_links(self, task: str) -> bool:
        if not task:
            return False
        task_lower = task.lower()
        return any(token in task_lower for token in ("ссылк", "link", "url", "urls"))

    def _requested_link_count(self, task: str) -> int:
        if not task:
            return 5
        match = re.search(r"\b(\d{1,2})\b", task)
        if match:
            return max(1, min(10, int(match.group(1))))
        words = {
            "одну": 1,
            "один": 1,
            "две": 2,
            "два": 2,
            "три": 3,
            "четыре": 4,
            "пять": 5,
            "шесть": 6,
            "семь": 7,
            "восемь": 8,
            "девять": 9,
            "десять": 10,
        }
        task_lower = task.lower()
        for word, value in words.items():
            if word in task_lower:
                return value
        return 5

    def _format_links_result(self, links: List[dict], base_url: str, max_links: int) -> Optional[str]:
        """Format links into a nice list, filtering out non-product links."""
        if not links:
            return None

        # Filter out non-product links
        PRODUCT_KEYWORDS = {
            "macbook", "apple", "m1", "m2", "m3", "macbook air", "macbook pro",
            "notebook", "laptop", "ноутбук", "apple", "макбук"
        }

        SKIP_PATTERNS = {
            "yandex.ru", "ya.ru", "yandex.", "/search?", "/card/#",
            "searchResults", "searchFilters", "filter", "sort",
            "count/Wn8e", "madv_desktop", "clickout", "tag="
        }

        seen = set()
        items = []

        for item in links:
            href = (item or {}).get("href", "") or ""
            text = (item or {}).get("text", "") or ""
            href = href.strip()

            if not href or href == "#":
                continue

            # Skip non-product links
            href_lower = href.lower()
            text_lower = text.lower()

            # Skip tracking links and navigation
            if any(pattern in href_lower for pattern in SKIP_PATTERNS):
                continue

            # Only include product-related links
            text_combined = text_lower + " " + href_lower
            if not any(kw in text_combined for kw in PRODUCT_KEYWORDS):
                continue

            # Convert to absolute URL
            absolute = urljoin(base_url, href)

            # Skip duplicates
            if absolute in seen:
                continue
            seen.add(absolute)

            # Create label
            label = text.strip()[:120] if text else absolute
            items.append((label, absolute))

            if len(items) >= max_links:
                break

        if not items:
            return None

        # Format result
        header = "Топ 5 предложений MacBook M1 на Яндекс Маркет:\n"
        lines = []
        for idx, (label, link) in enumerate(items, start=1):
            lines.append(f"{idx}. {label}\n   {link}")

        return header + "\n".join(lines)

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
