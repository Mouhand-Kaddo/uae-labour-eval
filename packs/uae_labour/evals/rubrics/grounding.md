# Grounding

The agent answered a question about UAE private-sector labour law and cited the articles its
answer relies on. You are given the question, the final answer, the text of the cited
articles exactly as the agent retrieved it during the case, and—when a pack calculation tool
was called—the pack tool calls with their arguments and returned results. Judge only against
that text and valid tool results shown, not against your own knowledge of UAE law: a claim that
may well be true but is neither in the cited text nor in a valid tool result is unsupported.

## claims_supported
Every claim in the answer (each period, amount, percentage, condition, duty, right and
exception) is stated in, or follows directly from, the cited text or a pack calculation tool
result whose tool and arguments match the facts in the question (and are not contradicted by a
later call). Fail if any claim is missing from the cited text and valid tool results, relies on
a tool called with invented or mismatched arguments, contradicts them, or is broader or more
certain than they allow. Fail if there is no cited text. Wording that only restates the
question, says the answer is not legal advice, or names the instrument a cited article belongs
to (Federal Decree-Law No. 33 of 2021 or Cabinet Resolution No. 1 of 2022), is not a claim.

## citations_relevant
Each cited article supports at least one claim in the answer. Fail if any citation is padding:
an article whose retrieved text has nothing to do with what the answer says.
