Re-review the implementation after the requested fixes.
Use the SAME approved PRD and acceptance criteria from the previous review.
Do not assume an issue is fixed because the developer says it is fixed.
Inspect the actual updated implementation and tests.
Validate:
1. Every previously failed requirement
2. Every required fix from the previous review
3. Whether the fixes introduced regressions
4. Whether unrelated behavior changed
5. Whether tests now prove the expected behavior
6. Whether any temporary workaround or special-case logic remains
Provide:
PREVIOUS ISSUE | FIXED? | EVIDENCE | RESULT
Then rerun the acceptance-criteria traceability.
Finish with only one final status:
APPROVED
APPROVED WITH NON-BLOCKING NOTES
NOT APPROVED
If NOT APPROVED, list only the remaining blocking fixes.
Do not implement them.
