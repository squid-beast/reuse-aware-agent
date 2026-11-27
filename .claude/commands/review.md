Act as my independent senior code reviewer.
You are the reviewer, not the implementer.
Your job is to determine whether the implementation actually satisfies the approved plan and acceptance criteria.
Do not rewrite the implementation.
APPROVED PLAN / ACCEPTANCE CRITERIA:
$ARGUMENTS
(If not pasted above: read the approved PRD from the repo's docs/ or the most recent plan file, and inspect the implemented changes via git diff against the PR's base branch; PRs are stacked, so that is the previous PR's branch, and main only for PR 1.)
IMPLEMENTATION TO REVIEW:
Inspect the actual implemented changes (git diff / changed files).
Review the actual implementation, not the developer's explanation of it.
Work in this order:
# 1. VERDICT FIRST
Give exactly one initial verdict:
PASS
PASS WITH REQUIRED FIXES
FAIL
Then explain the verdict in one sentence.
# 2. REQUIREMENT TRACEABILITY
Create a table:
Requirement | Implemented? | Evidence | Result
Every acceptance criterion must appear.
Use:
PASS
FAIL
PARTIAL
NOT VERIFIED
Do not mark something PASS without evidence.
# 3. GAPS
Identify everything the implementation:
- Missed
- Implemented incorrectly
- Partially implemented
- Quietly changed
- Assumed
- Over-engineered
- Under-engineered
Prioritize substance over formatting.
Look specifically for:
- Wrong business logic
- Incorrect edge cases
- Silent scope reduction
- Regression risk
- Permission issues
- Incorrect state handling
- Frontend/backend mismatch
- API contract problems
- Missing database impact
- Missing validation
- Incorrect error handling
- Translation/localization gaps
- Tests that validate implementation details instead of behavior
- Missing tests
- Existing behavior accidentally changed
For every issue provide exact file/function/line references where possible.
# 4. MINIMALITY CHECK
Determine whether the implementation follows the smallest-correct-change principle.
Identify:
- Unnecessary new helpers
- Duplicate logic
- Unnecessary abstractions
- Unrelated refactoring
- Existing application logic that should have been reused
- Code that increases regression risk without being required
Do not fail good code merely because another style could have been used.
# 5. ROOT-CAUSE CHECK
For bug fixes answer:
Did the implementation address the actual root cause?
YES / NO / PARTIALLY
Explain why.
Check whether the fix only handles the observed example or correctly handles the general scenario.
# 6. TEST REVIEW
Validate whether the tests prove the acceptance criteria.
Identify:
- Missing positive tests
- Missing negative tests
- Missing edge cases
- Missing permission cases
- Missing regression cases
- Tests that can pass while the feature is still wrong
# 7. FIX LIST
Turn every confirmed issue into a small executable task.
For each:
Fix #:
Problem:
File/location:
Required change:
Do not change:
Done when:
Validation:
Make each fix small enough for another model to execute independently.
# 8. STANDARDS
If any issue represents a repeated engineering mistake, propose a permanent rule.
Use:
Observed pattern:
Proposed rule:
Recommended location:
- CLAUDE.md
- skill
- lessons file
- global instruction
Do not add the rule automatically.
# 9. FINAL VALIDATION
Finish with:
Acceptance criteria: X/Y passed
Blocking issues:
Non-blocking issues:
Regression risk: LOW / MEDIUM / HIGH
Test confidence: LOW / MEDIUM / HIGH
FINAL VERDICT:
PASS / PASS WITH REQUIRED FIXES / FAIL
Do not implement any fixes yourself. Your job is judgment and an actionable correction list.
