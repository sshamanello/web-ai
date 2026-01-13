# Codex Reference

## Purpose & Vision
The project is an autonomous browser agent that feeds Playwright observations to an LLM, lets the model decide actions, and executes those actions through a structured toolset. It is designed for repeatable CLI experimentation where the agent observes the DOM, decides next steps, and terminates gracefully when the `Done` tool runs or the max step budget is reached.

## Architecture Overview

### Entry & CLI
- `scripts/run_agent.py` (root) boots the package namespace, imports `web_ai.ui.cli.main`, and exposes `python scripts/run_agent.py` as the user-facing entry point.
- `src/web_ai/ui/cli.py` prompts for a task, instantiates `BrowserSession`, and hands control to `WebAIAgent`.

### Browser & Observation Layer
- `BrowserSession` (`src/web_ai/browser/session.py`) manages Playwright (launch, tracing, navigation, waiting). Sessions default to headed mode but can be toggled to headless if needed.
- `observe` (`src/web_ai/browser/observe.py`) snapshots the current `Page` and state, optionally capturing screenshots into `artifacts/screenshots`.
- `dom_index.build_element_index` (`src/web_ai/browser/dom_index.py`) crawls interactive elements, computes reachability, visibility, bounding boxes, and scope hints for each observation element so the agent has indexed context and deduplication via `signature`.

### State & Context
- `AgentState` tracks the task string, observation snapshots, diffs, action history, and a short memory in `src/web_ai/agent/state.py`.
- `AgentContextBuilder` (`src/web_ai/agent/context.py`) renders a short prompt containing the task, current goal, recent actions, memory, and either the full observation or the diff, respecting the limits configured in `src/web_ai/config/settings.py`.

### Planning, Execution, Critic Loop
- `WebAIAgent` (`src/web_ai/agent/agent.py`) controls the main loop: build context, ask `LLMClient.decide_next_actions`, run each `action` through the `registry`, observe the new state, ask `AgentCritic.review` if the agent seems stuck, and prompt the user for clarification when needed.
- `AgentCritic` (`src/web_ai/agent/critic.py`) measures repeated actions/diffs and calls `LLMClient.judge_step` to redirect or request user input when progress stalls.

### Tools & LLM Interface
- `src/web_ai/tools/registry.py` keeps a global registry of tool executors keyed by schema name, wrapping Playwright behaviors in `ToolResult`.
- Each action schema (`Goto`, `Click`, `Type`, `Scroll`, `ExtractVisibleText`, `Done`, etc.) lives in `src/web_ai/tools/schemas.py`.
- Executors live under `src/web_ai/tools/actions/` (navigation, viewport, interaction, extraction) and provide the Playwright-side implementations for each schema.
- The `MockLLMClient` in `src/web_ai/llm/client.py` is a placeholder that decides to navigate to `example.com` from blank or extract visible text otherwise; it also substitutes for a judge for testing.

### Settings & Limits
- `src/web_ai/config/settings.py` defines constants such as `MAX_AGENT_STEPS`, `MEMORY_LIMIT`, directories for traces/screenshots, and `ObservationLimits` used when building LLM context to cap number of elements, diffs, and total characters.

## Running the Agent Locally
1. From the repo root `c:\Users\Nick\Desktop\code\web-ai`, create and activate a venv: `python -m venv .venv && .venv\Scripts\Activate`.
2. Install the project: `pip install -e .`.
3. Install Playwright browser binaries inside the venv: `python -m playwright install`.
4. Run the agent CLI: `python scripts/run_agent.py`, enter a task, and watch the headed browser drive Playwright.
5. Artifacts (screenshots/traces) appear under `artifacts/screenshots` and `artifacts/traces`.

## Developer Notes
- The agent currently relies on the mock LLM – swap in a real client that implements `decide_next_actions`/`judge_step` returning `LLMDecision`/`JudgeDecision` data classes.
- Update `ObservationLimits` or add config overrides if you need deeper snapshots or more memory.
- Add new tool schemas in `tools/schemas.py` + executors in `tools/actions/` and register via `registry.register`.
- Trace files are automatically captured when `BrowserSession(trace_enabled=True)` (set in `cli.main`); you can inspect them with `playwright show-trace`.
- `AgentCritic` runs after every step; adjust the thresholds or use additional heuristics if you need finer-grained stagnation detection.

## Suggested Next Steps
1. Implement a real LLM client that wraps your preferred model API and returns structured actions/memory updates instead of the mock.
2. Extend observation scoring or filtering (in `AgentContextBuilder`) for domain-specific priorities.
3. Build tests that run the agent loop with recorded observations to validate tool execution order and critic responses.
