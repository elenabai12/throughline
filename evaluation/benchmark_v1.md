# ML Foundations — Statistical Learning Theory

ThroughLine learning-quality benchmark, version 1.

This is a small manual benchmark for introductory ML learners, not an automated
judge or a claim of measured learning gains. Keep these ten questions fixed for
the first comparison round. Optimization and other ML topics are future scope.
Do not change model prompts as part of recording a baseline.

**Passing JSON/schema validation establishes structural consistency, not
mathematical truth.** Check the actual claims, assumptions, equations, and
relationships in both the tutor answer and the sidebar. Resolve uncertain claims
using a trusted textbook or instructor review, not another model's agreement.

## Reference conventions

Let S = {(x_i, y_i)} for i = 1, ..., m be a labeled sample, D a distribution over
input-label pairs, H a hypothesis class, h a predictor, and ell a loss function.
Equivalent, clearly defined notation is acceptable. The mathematical references
below use LaTeX notation for these quantities.

Expected concepts are a reviewer checklist, not a demand to put every concept in
the prerequisite sidebar. Select only prerequisites that help explain the current
question. Relationships may be expressed in different valid ways; assess their
meaning and rationale rather than requiring an exact graph or fixed edge count.

## Fixed questions and reference checklists

### Q01 — Prediction, loss, and risk

**Question:** What is the difference between a model's prediction, its loss on one
example, and its risk? Use binary classification as an example.

- **Learning objective:** Distinguish a prediction, per-example error, and
  population performance.
- **Expected concepts:** Classifier, zero-one loss, population risk.
- **Reference checklist:** h(x) is a prediction; zero-one loss is
  $\ell(h(x),y)=\mathbf{1}[h(x)\ne y]$; risk averages loss under D.
- **Essential relationships:** Prediction and label determine per-example loss;
  averaging that loss over D defines risk because different examples occur with
  different probabilities.
- **Common misconceptions:** Loss and risk are interchangeable; risk is a
  probability that a model is "wrong" without specifying the example distribution.

### Q02 — Why expectation?

**Question:** Why is true error defined as an expectation over a probability
distribution? Does that mean every possible example is equally likely?

- **Learning objective:** Understand expectation as probability-weighted averaging.
- **Expected concepts:** Probability distribution, expectation, loss.
- **Reference checklist:** Risk weights losses by how often input-label pairs
  occur. Uniform averaging is a special case, not the general definition. In a
  discrete setting, $L_D(h)=\sum_{x,y}D(x,y)\ell(h(x),y)$; expectation also applies
  beyond discrete distributions.
- **Essential relationships:** D supplies the weights used by expectation;
  expectation aggregates loss to describe performance on new draws from D.
- **Common misconceptions:** Expectation always means an unweighted average;
  taking expectation over x alone automatically handles arbitrary random labels y.
  An x-only formulation needs an appropriate label assumption or conditional
  expectation; it is not inherently wrong when those details are supplied.

### Q03 — What ERM minimizes

**Question:** What does empirical risk minimization actually minimize, and why does
minimizing training error not guarantee minimum true error?

- **Learning objective:** Separate the observable training objective from the
  population objective.
- **Expected concepts:** Empirical risk, population risk, hypothesis class.
- **Reference checklist:** ERM selects $\hat h\in\arg\min_{h\in\mathcal H}L_S(h)$
  when a minimizer exists. The finite sample need not perfectly represent D.
  Distinguish exact ERM from approximate numerical optimization when relevant.
- **Essential relationships:** The sample defines empirical risk; ERM minimizes
  that quantity within H; sampling uncertainty means its minimizer need not
  minimize population risk.
- **Common misconceptions:** ERM directly minimizes true error; it searches every
  possible predictor; any numerical optimizer finds an exact global minimizer.

### Q04 — Zero training error and generalization

**Question:** Two classifiers both have zero training error. Can one generalize
much worse than the other? Explain why.

- **Learning objective:** Recognize that training fit alone does not establish
  generalization.
- **Expected concepts:** Overfitting, finite samples, model capacity.
- **Reference checklist:** Classifiers can agree on the training sample and differ
  elsewhere. Zero training error alone does not determine their population risks.
- **Essential relationships:** Training constrains predictions only on observed
  examples; different behavior on unobserved examples can yield different risks.
  Class complexity affects what can be concluded from training performance.
- **Common misconceptions:** Zero training error proves learning; a more complex
  model necessarily generalizes worse; a simpler model is always better.

### Q05 — Training, validation, and test data

**Question:** Why should we separate training, validation, and test data? What goes
wrong if we repeatedly choose models using the test set?

- **Learning objective:** Understand evaluation independence and selection bias.
- **Expected concepts:** Parameter fitting, model selection, held-out evaluation.
- **Reference checklist:** Training fits parameters; validation guides selection;
  an untouched test set evaluates the selected model on the target distribution.
  Repeated test-guided selection makes the result optimistically selected.
- **Essential relationships:** Selection adapts a model to the data used for that
  selection; keeping test data independent supports a credible final estimate.
- **Common misconceptions:** Test estimates remain unbiased after unlimited
  tuning; validation and test sets have identical operational roles; splitting
  alone guarantees reliable evaluation under leakage or distribution shift.

### Q06 — The i.i.d. assumption

**Question:** What does the i.i.d. assumption mean in supervised learning, and what
can fail if deployment data comes from a different distribution?

- **Learning objective:** Understand the scope of standard generalization claims.
- **Expected concepts:** Independence, identical distribution, distribution shift.
- **Reference checklist:** Training observations are independent draws from the
  same D. Standard guarantees concern risk under that D; deployment under another
  distribution changes the target risk and may invalidate the guarantee.
- **Essential relationships:** Independence and a shared distribution support
  standard concentration arguments; distribution shift breaks the link between
  training-distribution risk and deployment-distribution risk without extra
  assumptions.
- **Common misconceptions:** Identically distributed means identical examples;
  i.i.d. requires features within an example to be mutually independent;
  generalization guarantees transfer automatically to every deployment setting.

### Q07 — Sampling uncertainty for one classifier

**Question:** For a classifier chosen before seeing the evaluation sample, how can
its measured error differ from true error? What do sample size and confidence
change?

- **Learning objective:** Interpret finite-sample uncertainty for a fixed predictor.
- **Expected concepts:** Bernoulli loss, empirical mean, concentration, confidence.
- **Reference checklist:** With i.i.d. zero-one losses, measured error fluctuates
  around risk. More samples improve concentration; demanding higher confidence
  requires more samples for the same tolerance, or a wider bound at fixed m.
- **Essential relationships:** Independent bounded losses permit a concentration
  bound; that bound connects sample size, deviation tolerance, and failure
  probability. See the fixed-classifier formula below.
- **Common misconceptions:** Frequentist confidence is a probability distribution
  over a fixed unknown risk after observing the interval; a fixed-classifier bound
  automatically covers unrestricted selection using that same sample.

### Q08 — Choosing among many classifiers

**Question:** Why does choosing among many classifiers require a different
generalization argument from evaluating one fixed classifier? Consider a finite
hypothesis class.

- **Learning objective:** Understand selection effects and uniform convergence.
- **Expected concepts:** Finite hypothesis class, union bound, ERM.
- **Reference checklist:** Selection can favor a hypothesis with unusually low
  measured error. A simultaneous bound over all h in H handles data-dependent
  selection from that fixed class. See the finite-class formula below.
- **Essential relationships:** A fixed-hypothesis bound and union bound yield
  simultaneous validity; simultaneous validity includes the selected hypothesis,
  even though its identity depends on the sample. Explain why this addresses
  selection, not just that "more models need more data."
- **Common misconceptions:** Directly substituting a training-selected model into
  a fixed-model bound is sufficient; the union bound requires independent
  hypotheses; class complexity depends only on parameter count.

### Q09 — Realizable PAC learning

**Question:** In realizable PAC learning, what do epsilon and delta mean? What is
assumed when we say a learner finds a consistent hypothesis?

- **Learning objective:** Interpret PAC guarantees, consistency, and realizability.
- **Expected concepts:** Accuracy tolerance, failure probability, realizability,
  consistency.
- **Reference checklist:** Epsilon bounds population error; delta bounds the
  probability of exceeding the tolerance over random samples (and learner
  randomness, if any). Realizability assumes a zero-population-error hypothesis
  exists in H; consistency means zero training error, a different statement.
- **Essential relationships:** Under appropriate sample-size and class conditions,
  realizability makes consistency attainable, and sufficient i.i.d. data links a
  consistent learner to small population error with high probability.
- **Common misconceptions:** Consistent means correct everywhere; epsilon is
  training error; delta is the error rate; realizability makes any algorithm
  succeed regardless of its behavior or sample size.

### Q10 — Agnostic PAC learning and noise

**Question:** If labels are noisy and no classifier in our hypothesis class has
zero true error, can learning still succeed? How does agnostic PAC learning
describe success?

- **Learning objective:** Understand excess risk rather than guaranteed zero error.
- **Expected concepts:** Agnostic learning, best-in-class risk, label noise.
- **Reference checklist:** Success means approaching the best risk achievable
  within H, with high probability, under appropriate learnability and sample-size
  conditions. Noise can create irreducible error; the best-in-class risk can also
  exceed the Bayes risk because H is restricted.
- **Essential relationships:** Without realizability, best-in-class risk supplies
  the reference level; epsilon measures excess risk above that level. Noise can
  limit absolute accuracy without preventing improvement toward that reference.
- **Common misconceptions:** Agnostic PAC guarantees absolute risk below epsilon;
  the best predictor in H must be Bayes optimal; all remaining error is overfitting.

## Mathematical reference formulas

### Loss, population risk, empirical risk, and ERM (Q01–Q03)

$$
\ell(h(x),y)=\mathbf{1}[h(x)\ne y],\qquad
L_D(h)=\mathbb E_{(x,y)\sim D}[\ell(h(x),y)].
$$

$$
L_S(h)=\frac1m\sum_{i=1}^m\ell(h(x_i),y_i),\qquad
\hat h\in\arg\min_{h\in\mathcal H}L_S(h).
$$

Zero-one loss is the classification example; the risk definitions extend to
other losses when the expectations exist. True classification error is a
probability of misclassification under zero-one loss.

### Fixed-classifier concentration (Q07)

For a classifier fixed independently of the evaluation sample, with i.i.d.
zero-one losses and epsilon > 0, Hoeffding's inequality gives

$$
\Pr_{S\sim D^m}\bigl(|L_S(h)-L_D(h)|>\epsilon\bigr)
\le 2e^{-2m\epsilon^2}.
$$

For example, $m\ge\ln(2/\delta)/(2\epsilon^2)$ is sufficient to make this
upper bound at most delta, for 0 < delta < 1.

### Finite-class uniform convergence (Q08)

For a fixed, finite, nonempty H and the same sampling/loss assumptions, a union
bound gives

$$
\Pr_{S\sim D^m}\!\left(\exists h\in\mathcal H:
|L_S(h)-L_D(h)|>\epsilon\right)
\le 2|\mathcal H|e^{-2m\epsilon^2}.
$$

Thus $m\ge\ln(2|\mathcal H|/\delta)/(2\epsilon^2)$ suffices for uniform
deviation at most epsilon with probability at least 1 - delta. On that event,
exact ERM has excess risk at most **2 epsilon**, not automatically epsilon.
To obtain excess risk epsilon from this argument, use a uniform-deviation
tolerance of epsilon/2. A bound above 1 is uninformative, not a probability
greater than 1. The union bound does not require independence among hypotheses.

### Realizable and agnostic PAC targets (Q09–Q10)

Under realizability and the appropriate learnability/sample-size assumptions:

$$
\Pr_{S\sim D^m}\bigl(L_D(\hat h)\le\epsilon\bigr)\ge1-\delta.
$$

The agnostic target compares against the best achievable risk within H:

$$
\Pr_{S\sim D^m}\!\left(
L_D(\hat h)\le\inf_{h\in\mathcal H}L_D(h)+\epsilon
\right)\ge1-\delta.
$$

Include learner randomness in these probabilities when applicable. PAC
learnability concerns a learner succeeding uniformly over the allowed
distributions with sufficient samples; a good result on one dataset alone is
not a PAC guarantee. These statements do not claim every H is learnable.

Equivalent notation and valid alternative arguments receive full credit.
Q04–Q06 do not need equations merely to appear mathematical.

**Academic reference:** Shai Shalev-Shwartz and Shai Ben-David, *Understanding
Machine Learning: From Theory to Algorithms* (2014), especially the treatments
of PAC learning, finite classes, and uniform convergence. Use the textbook to
resolve disputed claims and record the relevant section in evaluator notes.

## Manual scoring rubric

Score each dimension 0, 1, or 2; the maximum is 10 per question. Do not reward
length, mathematical decoration, or extra edges by themselves.

| Dimension | 2 — Meets expectations | 1 — Needs improvement | 0 — Substantial failure |
| --- | --- | --- | --- |
| Mathematical correctness | Claims, equations, and necessary assumptions are correct in both answer and sidebar. | Minor imprecision or omission that does not change the central conclusion. | A materially false definition, equation, assumption, guarantee, or conclusion in either output. |
| Explanation relevance | Answers the question first, develops a logically coherent explanation accessible to a novice, and avoids unnecessary verbosity. | Mostly relevant, but delays the answer, assumes unexplained knowledge, has a reasoning gap, or includes distracting repetition/detail. | Misses the question or gives an incoherent or inaccessible explanation that obscures the central idea. |
| Prerequisite relevance | Selects a small set of useful foundations and explains why the learner needs them here. | Mixes useful prerequisites with repetition, weak justification, or unnecessary concepts. | Prerequisites are misleading or irrelevant, or essential foundations are absent. |
| Notation accuracy | Symbols and variable scope are correct, defined, and consistent across both answer and sidebar; essential formulas are usable. | A small ambiguity, formatting issue, or missing definition. | Material symbol inconsistency, incorrect variable scope, or an unusable essential formula in either output. |
| Relationship quality | Connections have correct meaning/direction and explain WHY each connection exists through a specific mathematical or conceptual role. | Connections are plausible but vague, redundant, incomplete, or merely assert that concepts are related without explaining why. | False dependencies, reversed definitions, invented derivations, or incoherent connections. |

- Record the exact offending claim or omission and whether it occurs in the
  tutor answer or a named sidebar section. Scores alone are insufficient.
- A mathematical-correctness score of 0 requires review regardless of the total.
  A high aggregate cannot override a false mathematical claim.
- Notation accuracy applies even when the two outputs look correct separately
  but use the same symbol inconsistently. Required definitions omitted entirely
  should not earn full credit just because no malformed formula is visible.
- Empty relationships can earn full credit when no useful connection is warranted;
  do not award full credit if a question's essential connection is missing.
- Fallback warnings are operational evidence. Judge the content actually visible;
  a graceful fallback does not substitute for missing educational relationships.
- Blank scores mean **not evaluated**, not zero. If no usable response is
  produced, retain the failed attempt and note the failure rather than silently
  treating it as a completed, scored response.

## Session isolation: inspect before evaluating

Inspected at hackathon/nebius commit
`774ffb57b5c8c85adfbfdbf8846655374f0a99dd`:

- `app_canonical.py` creates one module-level `SQLiteSession` named
  `canonical_trial_session` in `tutor_history.db`, beside the application file.
- Every `respond()` call passes that same session to the tutor runner. Its stored
  messages can therefore persist across questions, browser refreshes, and app
  restarts. Browser chat history is separate from this model context.
- There is no application reset handler connected to this SQLite session.
  Clearing a chat display or opening a new tab is **not** verified isolation.
- Original `app.py` uses `nebius_hackathon_test` in the same database. The IDs
  separate those two conversations, but the canonical ID is shared by canonical
  app requests; it is not unique per browser user or benchmark question.
- The installed Agents SDK exposes `await session.clear_session()`. Inspection
  confirms it deletes messages/session metadata for that session ID only.

### Safe manual reset without changing application code

Use the canonical trial app for this benchmark. Stop the application before
backing up or clearing history, and do not evaluate concurrently with another
user. The following commands are instructions for the evaluator; creating this
benchmark does not execute them or clear any history.

First, from the repository root with the app stopped, make a backup once before
the pilot. Use your application's Python environment (`python` below, or
`.venv/bin/python` if appropriate):

```bash
python - <<'PY'
from datetime import datetime
from pathlib import Path
import sqlite3

db = Path("tutor_history.db").resolve()
if db.exists():
    backup = db.with_name("tutor_history.before-eval-" +
                          datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".db")
    if backup.exists():
        raise FileExistsError(backup)
    with sqlite3.connect(db) as source, sqlite3.connect(backup) as target:
        source.backup(target)
    print("History backup:", backup)
else:
    print("No existing history database to back up.")
PY
```

Before **each** question, with the app stopped and from the same repository root,
clear only the canonical trial session using the SDK's public API:

```bash
python - <<'PY'
import asyncio
from pathlib import Path
from agents import SQLiteSession

db = Path("tutor_history.db").resolve()
if db.exists():
    session = SQLiteSession("canonical_trial_session", str(db))
    asyncio.run(session.clear_session())
    assert asyncio.run(session.get_items()) == [], "Session was not cleared"
    print("Canonical trial session is empty.")
else:
    print("No stored history; the next app start creates a fresh database.")
PY
```

This clears the canonical trial conversation, including any previous personal
messages in it; hence the backup. It does not delete the database or clear the
original app's differently named session. If the local SDK lacks these methods,
stop and check its documentation; do not guess database table names or delete the
whole database. Do not import `app_canonical` in the reset command.

## Recording results and the Q02/Q03/Q08 pilot

`results_template.csv` has one unscored row per question. Duplicate it for each
configuration/run rather than overwriting previous observations. Set one run ID
for a fixed configuration, and record the exact evaluated commit using
`git rev-parse HEAD`. Record tutor and extractor providers/models separately.
At the inspected commit, `ollama` selects `qwen3:8b`; `nebius` selects
`nvidia/nemotron-3-super-120b-a12b`. Verify these against the code you actually run.
Never put API keys or `.env` contents in evaluation records.

1. Use the local canonical application and keep its existing provider settings
   fixed for the pilot. Back up history as described above.
2. Reset the canonical session. Start `python app_canonical.py` using the same
   Python environment as your normal app. The trial app uses local port 7861.
   Open its interface in a fresh page to clear the displayed chat too.
3. Paste **Q02's exact question**. Wait for the sidebar to finish or fail. Copy the
   complete tutor answer and all four sidebar sections into the corresponding
   CSV cells, including any fallback/error messages. Save timing or extraction
   observations in `operational_notes`; do not rewrite the output to correct it.
4. Stop the app, reset the canonical session, restart, and use a fresh page for
   **Q03**. Repeat the same sequence for **Q08**. Do not add follow-up questions
   within these baseline trials.
5. Score each saved attempt against its checklist and the five rubric dimensions.
   In explanation relevance, ask: did it answer first, make the reasoning follow,
   explain unfamiliar terms, and avoid unnecessary detail? In relationship
   quality, ask: does each rationale explain WHY this edge helps understanding?
6. Record specific errors and evaluator notes. Leave the other seven questions
   unscored for this pilot. Do not silently replace failures with better retries;
   give any retry a distinct run ID and explain why it was made.

Use a CSV-capable spreadsheet so commas, quotes, and multiline responses are
escaped correctly. Scores must be integers 0–2 or blank while unscored. Put
`yes` in `session_reset_confirmed` only after the reset/fresh-state check above;
otherwise record `no` or `unknown` and flag the attempt as context-contaminated.
The remaining seven questions should have blank reset status until attempted.

Local Ollama inference requires a working local server/model; selecting Nebius
can incur charges when you manually submit questions. No live calls are required
to review these files, and no live calls were run to create this benchmark.

Compare patterns and concrete defects before changing prompts. These ten
examples are a diagnostic baseline; a single response per question cannot
establish statistical reliability or actual learning gains. Repeat selected
questions later if generation variability could explain an apparent improvement.
