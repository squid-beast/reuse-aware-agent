Act as my senior technical planning lead.
I need a complete implementation plan for the following task before any code is changed.
TASK / GOAL:
$ARGUMENTS
Do not implement anything yet.
First investigate the existing application.
Before producing the plan:
1. Understand the current behavior.
2. Identify the expected behavior.
3. Trace the relevant existing implementation.
4. Search for similar logic elsewhere in the application.
5. Identify frontend, backend, API, database and permission impact where applicable.
6. Identify regression risks.
7. Identify tests that already cover this area.
8. Ask me only questions whose answers could materially change the implementation.
Do not invent missing business rules.
Then produce the implementation PRD using this structure:
# 1. OBJECTIVE
Explain:
- What is changing
- Why it is changing
- Who is affected
- Expected user-visible outcome
# 2. CURRENT BEHAVIOR
Describe exactly how the application behaves today.
Reference relevant files/functions/components where possible.
# 3. EXPECTED BEHAVIOR
Translate the acceptance criteria into explicit expected behavior.
Include edge cases.
# 4. EXISTING IMPLEMENTATION
Identify:
- Relevant files
- Components
- Services
- API endpoints
- Backend handlers/services
- Models/DTOs
- Database objects
- Existing helper functions
- Existing similar implementations
Explain what can be reused.
# 5. ROOT CAUSE
If this is a bug, identify the underlying cause.
Do not recommend symptom-level patches if a general root-cause fix exists.
# 6. CONSTRAINTS
Follow these constraints:
- Prefer the smallest correct change.
- Preserve existing behavior.
- Reuse existing patterns.
- Avoid unnecessary abstractions.
- Avoid unrelated refactoring.
- Do not introduce a new UI/UX pattern when an existing one exists.
- Maintain permission behavior.
- Maintain translations/localization.
- Minimize regression risk.
# 7. SUCCESS CRITERIA
Create a checklist that can be independently verified.
Each acceptance criterion should have a corresponding validation check.
# 8. IMPLEMENTATION PLAN
Break the work into small tasks in execution order.
For each task provide:
Task:
Files likely affected:
Exact change:
Why:
Regression risk:
Done check:
# 9. TEST PLAN
Include:
- Existing tests affected
- New tests needed
- Positive cases
- Negative cases
- Boundary cases
- Permission cases
- Regression cases
# 10. MANUAL QA PLAN
Give exact steps QA/developer can follow to validate the feature through the application.
Include expected result for every step.
# 11. HANDOFF NOTES
Explain anything a fresh developer/model would need to continue this task without relying on conversation history.
Finally provide:
RECOMMENDED IMPLEMENTATION ORDER
and
OPEN QUESTIONS / UNRESOLVED ASSUMPTIONS
Do not write code until I explicitly approve this plan.
