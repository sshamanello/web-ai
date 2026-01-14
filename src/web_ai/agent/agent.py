"""Orchestrates observation, planning, and tool execution for the agent."""

from __future__ import annotations

from typing import List, Optional

from ..agent.context import AgentContextBuilder
from ..agent.critic import AgentCritic
from ..agent.state import AgentState
from ..browser.observe import observe
from ..config.settings import MAX_AGENT_STEPS, ObservationLimits
from ..llm.client import LLMClient
from ..tools.registry import ToolContext, registry
from ..tools.schemas import Done
from ..utils.logging import log_action, log_decision, log_info, log_step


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

    def run(self, task: str) -> None:
        state = AgentState(task=task)
        current_goal = task
        observation = observe(self.session.page, take_screenshot=True)
        log_info(
            f"Captured observation {observation.url} with {len(observation.elements)} elements"
        )
        diff = state.compute_diff(observation)
        state.update_observation(observation, diff)
        last_action_desc: Optional[str] = None

        for step in range(self.max_steps):
            log_step(step, current_goal)
            context_text = self.context_builder.build_context(
                state, current_goal, observation, diff, step
            )
            decision = self.llm_client.decide_next_actions(
                context_text, registry.tool_names()
            )
            if decision.next_goal:
                current_goal = decision.next_goal
            for memory_line in decision.memory_updates:
                state.add_memory_line(memory_line)
            log_decision(current_goal, [type(action).__name__ for action in decision.actions], decision.memory_updates)
            done_action_executed = False
            for action in decision.actions:
                action_desc = type(action).__name__
                tool_result = registry.execute(
                    action, ToolContext(self.session, observation)
                )
                state.record_action(action_desc, tool_result.message)
                log_action(action_desc, tool_result.message)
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
            post_diff = state.compute_diff(post_observation)
            feedback = self.critic.review(state, post_observation, post_diff, context_text)
            state.update_observation(post_observation, post_diff)
            observation = post_observation
            diff = post_diff
            if feedback.judge_decision:
                judge = feedback.judge_decision
                if judge.suggestion_goal:
                    current_goal = judge.suggestion_goal
                state.add_memory_line(
                    judge.summary or "Judge suggested a new direction"
                )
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
                return
        log_info("Reached maximum steps without finishing the task")

    def _ask_user_for_clarification(self) -> Optional[str]:
        try:
            clarification = input(
                "Agent is stuck. Provide clarification or press Enter to continue: "
            )
            return clarification.strip() or None
        except EOFError:
            return None
