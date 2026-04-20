"""Tests for planner strategies."""

from pyagents.planner.react import PlanAndExecutePlanner, ReActPlanner


def test_react_planner_instructions():
    planner = ReActPlanner()
    instructions = planner.get_system_instructions()
    assert "ReAct" in instructions
    assert "Thought" in instructions


def test_react_should_continue_empty():
    planner = ReActPlanner()
    assert planner.should_continue([], 10) is True


def test_react_should_continue_with_tool_calls():
    planner = ReActPlanner()
    steps = [{"tool_calls": [{"name": "search"}]}]
    assert planner.should_continue(steps, 10) is True


def test_react_should_stop_no_tool_calls():
    planner = ReActPlanner()
    steps = [{"tool_calls": []}]
    assert planner.should_continue(steps, 10) is False


def test_react_should_stop_max_iterations():
    planner = ReActPlanner()
    steps = [{"tool_calls": [{"name": "x"}]}] * 10
    assert planner.should_continue(steps, 10) is False


def test_plan_execute_planner():
    planner = PlanAndExecutePlanner()
    instructions = planner.get_system_instructions()
    assert "Plan" in instructions
    assert "Execute" in instructions
