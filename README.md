# Predicting CSC310 Final Exam Grades with Linear Regression

This is a new project using the professor's supplied anonymized gradebook.
It replaces the earlier KNN experiment with **linear regression written from
scratch using batch gradient descent**. NumPy performs arithmetic, Pandas loads
the CSV, and Matplotlib draws graphs. No scikit-learn estimator is used.

## START HERE (Windows / VS Code)
1. Extract the ZIP completely into a new folder, such as
   `C:\VSCODE STUFF\linear_regression_grades`.
2. Open that folder in VS Code with File > Open Folder.
3. Open Terminal > New Terminal and run:

```powershell
py -m pip install -r requirements.txt
py main.py
```

Run `main.py`, not `regression.py`. If `py` is unavailable use the full path to
your Python executable. On macOS/Linux use `python3` instead of `py`.
Python 3.10+ is recommended. The supplied CSV is included and the analysis runs
offline after dependencies are installed. Nothing is sent to an online ML service.

### Show one held-out prediction
```powershell
py main.py --demo 1
```
Student numbers are anonymous row positions, 1 through 21. The prediction shown
comes from a model that never trained on that student's row.

### Try a new example
```powershell
py main.py --predict 85 90 80
```
These values mean: assignments 1–5 average = 85%, quizzes 1–5 average = 90%,
midterm = 80%. This command predicts a final-exam percentage using a separate
model fitted to all 21 historical students. It is a demonstration, not a reliable
forecast for a different class. Its full-data fit is never used to score those
same students as if they were unseen.

## What exactly are we predicting?
**The final EXAM score, converted to a percentage.** The CSV has a `Final
(233081)` exam scored out of 15, and a DIFFERENT `Final Score` overall course
grade. This project predicts the exam, not the overall course grade.

The overall and exam-total columns include the final exam. Using those columns
as inputs would reveal part of the answer. They are excluded. Attendance is all
zero, and Section is constant, so neither is useful here. Extra credit, later
assignments/quizzes and duplicated current/unposted totals are also excluded.

If your group's approved target is the overall course grade, revise this target
with your professor before presenting. Simply including all gradebook totals
would largely reconstruct the grading formula instead of testing a useful
prediction. This choice is documented, not inferred as the instructor's intent.

## Data preparation
Source: `data/CSC310AnonymizedGrades.csv`, supplied by the user from a professor's
class. Original file bytes are preserved. There are 21 student records plus one
points-possible metadata row. The program explicitly removes that row.

Selected inputs, all expressed as percentages:
- Assignment average: sum of assignments 1–5 / total possible points × 100.
- Quiz average: sum of reading quizzes 1–5 / total possible points × 100.
- Midterm: points earned / 15 × 100.
Target: final-exam points / 15 × 100.

There are no missing values in these selected fields. A zero is a recorded zero,
not a missing value. Future blank/non-numeric entries cause a clear error instead
of silently becoming zero. Scores above the listed maximum are preserved, since
the gradebook includes such scores in some unselected assignments.

These inputs are a small, prespecified set to limit complexity for 21 records.
We did not select them by repeatedly testing combinations for the best score.
**The file does not contain dates. Confirm with the professor that the selected
grades were available before the final exam.** No claim of a validated midsemester
warning system is made. Confirm the intended passing cutoff separately if your
group later adds pass/fail classification.

## The algorithm
The multiple regression equation is:

`predicted_final_pct = intercept + b1*assignment_pct + b2*quiz_pct + b3*midterm_pct`

1. Calculate each input's mean and standard deviation on training rows only.
2. Standardize inputs: `(value - training_mean) / training_std`.
3. Start the intercept and coefficients at zero.
4. Predict using a weighted sum of inputs.
5. Compute errors and mean squared error (MSE).
6. Compute the gradient: `(2/n) * X.T @ (prediction - actual)`.
7. Update weights: `weights -= learning_rate * gradient`.
8. Stop when the largest absolute gradient is below 1e-8 or after 30,000 steps.

The learning rate is fixed at 0.05. All fits in the supplied run converged. A
zero-variance input gets standard deviation 1. Coefficients are converted back
to percentage units so the printed equation is easy to read. Predictions are
not clipped to 0–100, because ordinary linear regression is unbounded. Extrapolation
and out-of-range predictions are flagged in the interactive example command.

No library solver fits the actual model. `np.linalg.lstsq` appears ONLY in tests
as an independent mathematical check of the hand-coded gradient descent.

## Evaluation: why no 80/20 split?
With 21 students, a single test set would contain only about four students.
Instead, leave-one-out cross-validation (LOOCV) runs 21 fits: hold out one student,
train on the other 20, and predict the held-out student. Every student receives
one out-of-sample prediction. Scaling is refitted inside each fold. The held-out
student's inputs or target never affect that fold's training scaler or weights.

Compare three prespecified approaches on exactly the same held-out rows:
1. Training-mean baseline: predict the mean final grade of the other 20 students.
2. Simple linear regression: use only the midterm percentage.
3. Multiple linear regression: use both averages and the midterm.

No random split or seed is needed. No model hyperparameters are selected using
held-out results. Comparing these models is exploratory: selecting a winner here
does not replace evaluation on a new class. The final full-data model is for
future demonstrations, not an unbiased estimate of predictive performance.

## Results from the supplied file
| Model | MAE | RMSE | Pooled out-of-fold R² |
|---|---:|---:|---:|
| Training-mean baseline | 17.990 | 20.642 | -0.102 |
| Midterm only | 15.872 | 19.993 | -0.034 |
| Multiple regression | 16.123 | 20.200 | -0.056 |

MAE is mean absolute error. RMSE gives larger mistakes more weight. Both use
**percentage points**, not relative percentages or raw exam points. Multiple
regression's MAE of 16.123 percentage points is about 2.42 points on a 15-point
exam. Lower MAE/RMSE is better. Higher R² is better.

R² is calculated once across all 21 held-out predictions, not separately for
single-row folds. A negative R² means the squared errors exceed those from the
constant mean of all actual targets used in the mathematical R² denominator.
That denominator uses all targets; the honest deployable baseline instead uses
only the other 20 targets in each fold. Thus the regressions can beat the
cross-validated training-mean baseline while still having negative pooled R².
R² is NOT classification accuracy. -0.056 does not mean -5.6% accuracy.

On this small class, the midterm-only model has slightly lower errors than the
three-input model. The extra inputs do not improve cross-validated performance.
These results indicate weak predictive performance, not a highly accurate model.
Do not change inputs just to chase a higher score on the same students.

## Graphs (generated automatically every run)
Open the `results` folder in VS Code or File Explorer:
- `actual_vs_predicted.png`: one dot per held-out student. Dashed line = perfect prediction.
- `model_comparison.png`: MAE and RMSE across the three approaches.
- `residuals.png`: actual minus predicted for multiple regression. Zero = no error.
- `training_loss.png`: full-data gradient-descent MSE versus iteration. This shows
  optimization convergence, NOT accuracy on unseen students.

Every graph uses values calculated by the code on this CSV, not invented data.
Tables include `prepared_grades.csv`, `predictions.csv`, `metrics.csv` and
`summary.json` (coefficients, settings and convergence records for every fold).

## Files and checks
- `main.py`: reads/prepares data, evaluates models, runs demo and draws graphs.
- `regression.py`: from-scratch gradient descent, LOOCV and evaluation metrics.
- `test_regression.py`: seven checks, including comparison with an independent
  least-squares solution and a check that a held-out target cannot change its prediction.
- `PRESENTATION_NOTES.md`: explanations and suggested presentation outline.
- `results/`: included real results, regenerated when you run the program.

Run tests with `py -m unittest -v`. Avoid running pytest from a folder containing
unrelated coursework. To use a compatible updated export:
`py main.py --csv "path\to\grades.csv" --out results_updated`.

## Limitations and interpretation
21 students from one section do not establish generalization to another class.
LOOCV estimates are noisy and their folds overlap heavily. The model may make
large mistakes. Associations are not causal: a negative assignment coefficient
does not mean doing assignments harms exam grades. Correlated predictors and
small samples can make coefficients unstable. More classes and clear assessment
dates would support a stronger follow-up experiment.

The gradebook is class-provided, not an open dataset with a redistribution license.
Keep it within your authorized course group and follow the professor's sharing
instructions. Anonymous row numbers are only for matching predictions to rows.
