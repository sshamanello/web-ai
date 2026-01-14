"""Orchestrates observation, planning, and tool execution for the agent."""

from __future__ import annotations

import time
from typing import List, Optional

from ..agent.context import AgentContextBuilder
from ..agent.critic import AgentCritic
from ..agent.history import ActionEntry, AgentHistory
from ..agent.state import AgentState
from ..browser.observe import observe
from ..config.settings import MAX_AGENT_STEPS, ObservationLimits
from ..llm.client import LLMClient
from ..tools.registry import ToolContext, registry
from ..tools.schemas import Click, Done
from ..utils.logging import log_action, log_decision, log_error, log_info, log_step


class WebAIAgent:
    """Autonomous browser controller coordinated with an LLM."""

    def __init__(
        self,
        session,
        llm_client: LLMClient,
        max_steps: int = MAX_AGENT_STEPS,
        limits: ObservationLimits = ObservationLimits(),
    ) -> None:
        self.session = session
        self.llm_client = llm_client
        self.context_builder = AgentContextBuilder(limits)
        self.critic = AgentCritic(llm_client)
        self.max_steps = max_steps

    def run(self, task: str, cancel_check=None) -> AgentHistory:
        state = AgentState(task=task)
        history = AgentHistory()
        current_goal = task
        if not getattr(self.session, "page", None):
            log_error("Browser session has no active page.")
            return history
        observation = observe(self.session.page, take_screenshot=True)
        log_info(
            f"Captured observation {observation.url} with {len(observation.elements)} elements"
        )
        observation = self._handle_captcha_if_needed(
            state, observation, current_goal, cancel_check
        )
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
                )
                return history
            if decision.next_goal:
                current_goal = decision.next_goal
            for memory_line in decision.memory_updates:
                state.add_memory_line(memory_line)
            log_decision(
                current_goal,
                [type(action).__name__ for action in decision.actions],
                decision.memory_updates,
            )
            action_entries: List[ActionEntry] = []
            done_action_executed = False
            for action in decision.actions:
                if cancel_check and cancel_check():
                    log_info("Cancel requested; stopping actions.")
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
                if action_desc == Done.__name__:
                    log_info("Done action executed; concluding current run")
                    done_action_executed = True
                    break
                if not tool_result.success:
                    break
            post_observation = observe(self.session.page)
            log_info(
                f"Post-action observation {post_observation.url} with {len(post_observation.elements)} elems"
            )
            post_observation = self._handle_captcha_if_needed(
                state, post_observation, current_goal, cancel_check
            )
            post_diff = state.compute_diff(post_observation)
            feedback = self.critic.review(state, post_observation, post_diff, context_text)
            history.add_step(current_goal, post_observation.url, step, action_entries)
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
                )
                return history
            if completion_judge.is_done:
                history.mark_done(completion_judge.done_result or "Task completed.")
                log_info("Judge marked task as done.")
                return history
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
                return history
        log_info("Reached maximum steps without finishing the task")
        return history

    def _handle_captcha_if_needed(
        self,
        state: AgentState,
        observation,
        current_goal: str,
        cancel_check=None,
    ):
        if not self._looks_like_captcha(observation):
            return observation
        log_info("CAPTCHA detected. Please solve it in the browser to continue.")
        last_notice = time.monotonic()
        while True:
            if cancel_check and cancel_check():
                log_info("Cancel requested while waiting for CAPTCHA.")
                return observation
            time.sleep(2.0)
            refreshed = observe(self.session.page)
            if not self._looks_like_captcha(refreshed):
                log_info("CAPTCHA cleared; resuming automation.")
                self._try_click_continue(refreshed, state)
                return refreshed
            now = time.monotonic()
            if now - last_notice > 10:
                log_info("Still waiting for CAPTCHA to be solved...")
                last_notice = now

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

    def _ask_user_for_clarification(self) -> Optional[str]:
        try:
            clarification = input(
                "Agent is stuck. Provide clarification or press Enter to continue: "
            )
            return clarification.strip() or None
        except EOFError:
            return None
