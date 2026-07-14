# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the_claim is processed.

import json
from typing import Any
from pydantic import BaseModel, Field
from google.adk.workflow import Workflow, node, START
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.agents.context import Context
from google.adk.apps import App
from google.genai import types


# 1. Define Input Schema matching the test payloads
class ExpenseClaim(BaseModel):
    amount: float = Field(..., description="The total dollar amount of the expense claim.")
    submitter: str = Field(..., description="The email address of the employee submitting the claim.")
    category: str = Field(default="general", description="The category of the expense (e.g., software, travel).")
    description: str = Field(default="", description="Detailed description of the purchase.")
    date: str = Field(default="", description="The date the expense was incurred.")


def parse_input_to_claim(node_input: Any) -> ExpenseClaim:
    """Helper to dynamically parse initial inputs (dict, JSON, Content) into ExpenseClaim."""
    if isinstance(node_input, ExpenseClaim):
        return node_input
        
    if isinstance(node_input, dict):
        return ExpenseClaim(**node_input)
        
    # Extract text from Content or string
    text_content = ""
    if isinstance(node_input, types.Content):
        if node_input.parts:
            text_content = "".join([part.text for part in node_input.parts if part.text])
    elif isinstance(node_input, str):
        text_content = node_input
        
    if text_content:
        text_content = text_content.strip()
        # Try loading as JSON
        try:
            data = json.loads(text_content)
            if isinstance(data, dict):
                return ExpenseClaim(**data)
        except Exception:
            pass
            
    raise ValueError(f"Failed to parse input into a valid ExpenseClaim structure: {node_input}")


# 2. Router/Processor Node
@node
def process_claim(ctx: Context, node_input: Any) -> Event:
    """Processes the incoming claim and routes it based on the amount."""
    # Check if the incoming input is a plain decision text (for resumes)
    text_input = ""
    if isinstance(node_input, types.Content) and node_input.parts:
        text_input = "".join([p.text for p in node_input.parts if p.text]).strip().lower()
    elif isinstance(node_input, str):
        text_input = node_input.strip().lower()
        
    # If it is a decision text (and not a JSON string), route it directly to the review agent
    if text_input and not (text_input.startswith("{") and text_input.endswith("}")):
        if any(keyword in text_input for keyword in ["approve", "reject", "yes", "no"]):
            return Event(output=text_input, route="review")
        
    claim = parse_input_to_claim(node_input)
    # Save the serialized claim in the workflow state to preserve it across pauses
    claim_dict = claim.model_dump()
    
    if claim.amount < 100.0:
        return Event(output=claim, route="auto_approve", state={"claim": claim_dict})
    else:
        return Event(output=claim, route="review", state={"claim": claim_dict})


# 3. Auto Approve Node
@node
def auto_approve(ctx: Context, node_input: Any) -> Event:
    """Automatically approves claims under $100."""
    # Retrieve claim from state or node_input
    claim_dict = ctx.state.get("claim")
    claim = ExpenseClaim(**claim_dict) if claim_dict else node_input
    
    result = {
        "status": "APPROVED",
        "claim": claim.model_dump(),
        "reason": f"Claim of ${claim.amount:.2f} is under $100 and has been automatically approved.",
    }
    
    # Friendly UI output for the Web Playground
    ui_text = (
        f"✅ **Expense Approved Automatically!**\n\n"
        f"- **Submitter:** {claim.submitter}\n"
        f"- **Amount:** ${claim.amount:.2f}\n"
        f"- **Item Category:** {claim.category.title()}\n"
        f"- **Description:** {claim.description or 'No description provided'}\n"
        f"- **Reason:** Automatic approval for claims under $100."
    )
    
    return Event(
        output=result,
        content=types.Content(role="model", parts=[types.Part.from_text(text=ui_text)])
    )


# 4. Review Agent Node (HITL)
@node(rerun_on_resume=True)
async def review_agent(ctx: Context, node_input: Any):
    """Flags claims of $100 or more for manual reviewer approval."""
    # Retrieve the claim details from the workflow state
    claim_dict = ctx.state.get("claim")
    if not claim_dict:
        # Fallback if state is missing
        claim = parse_input_to_claim(node_input)
        claim_dict = claim.model_dump()
    else:
        claim = ExpenseClaim(**claim_dict)

    # Resolve decision from either node_input or resume_inputs
    decision = ""
    if isinstance(node_input, str):
        decision = node_input
    elif isinstance(node_input, types.Content):
        decision = "".join([p.text for p in node_input.parts if p.text])
        
    if not decision and ctx.resume_inputs:
        decision = ctx.resume_inputs.get("reviewer_decision", "")
        
    decision = decision.strip() if decision else ""
    # Make sure we don't treat the initial JSON payload as a decision
    if decision.startswith("{") and decision.endswith("}"):
        decision = ""
        
    decision = decision.lower() if decision else ""

    # If we have no decision yet, request one (HITL pause)
    if not decision:
        ui_text = (
            f"⚠️ **Expense Review Required**\n\n"
            f"An expense of **${claim.amount:.2f}** for **'{claim.category}'** "
            f"submitted by **{claim.submitter}** exceeds the $100 auto-approval threshold.\n\n"
            f"**Details:** {claim.description or 'None provided'}\n\n"
            f"Please review and type **'approve'** or **'reject'** below."
        )
        yield RequestInput(
            interrupt_id="reviewer_decision",
            message=ui_text
        )
        return

    # Process the decision
    if "approve" in decision or "yes" in decision:
        result = {
            "status": "APPROVED",
            "claim": claim_dict,
            "reason": "Claim approved by manual reviewer.",
            "reviewer_response": decision
        }
        ui_text = f"✅ **Expense Approved by Reviewer**\n\nReviewer noted: *\"{decision}\"*"
    else:
        result = {
            "status": "REJECTED",
            "claim": claim_dict,
            "reason": "Claim rejected by manual reviewer.",
            "reviewer_response": decision
        }
        ui_text = f"❌ **Expense Rejected by Reviewer**\n\nReviewer noted: *\"{decision}\"*"
        
    yield Event(
        output=result,
        content=types.Content(role="model", parts=[types.Part.from_text(text=ui_text)])
    )


# 5. Define Graph Workflow with compatible ADK 2.0 structures
root_agent = Workflow(
    name="ambient_expense_agent",
    description="Streamlines expense reporting by auto-approving claims under $100 and reviewing larger ones.",
    edges=[
        (START, process_claim),
        (process_claim, {"auto_approve": auto_approve, "review": review_agent})
    ]
)

app = App(
    root_agent=root_agent,
    name="ambient-expense-agent",
)
