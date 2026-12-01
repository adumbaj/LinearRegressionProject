"""Run with: py main.py. See README.md for setup and model assumptions."""
from pathlib import Path
import argparse
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from regression import LinearRegressionGD, regression_metrics, leave_one_out

ROOT = Path(__file__).resolve().parent
FEATURES = ['Assignments_1_to_5_pct', 'Quizzes_1_to_5_pct', 'Midterm_pct']

def load_grades(path):
    raw = pd.read_csv(path)
    # Canvas export: first data row contains possible points, not a student.
    if len(raw) < 2 or str(raw.iloc[0]['Assignments Current Score']).strip() != '(read only)':
        raise ValueError('Expected the supplied gradebook format with points-possible row.')
    maxima = raw.iloc[0]
    students = raw.iloc[1:].reset_index(drop=True)
    def find(pattern):
        found = [c for c in raw.columns if re.match(pattern,c)]
        if len(found) != 1:
            raise ValueError(f'Expected one column matching {pattern}, found {len(found)}')
        return found[0]
    assignments = [find(rf'^Assignment {i} -') for i in range(1,6)]
    quizzes = [find(rf'^Reading Quiz {i} \(') for i in range(1,6)]
    midterm, final = find(r'^Midterm \('), find(r'^Final \(')
    selected = assignments + quizzes + [midterm,final]
    scores = students[selected].apply(pd.to_numeric, errors='coerce')
    possible = pd.to_numeric(maxima[selected],errors='coerce')
    if possible.isna().any() or (possible <= 0).any():
        raise ValueError('Selected columns must have positive possible-point values.')
    if scores.isna().any().any():
        raise ValueError('Selected grades contain blanks/non-numeric entries. Clarify missing grades before running.')
    if not np.isfinite(scores.to_numpy()).all() or (scores < 0).any().any():
        raise ValueError('Selected grades must be finite and nonnegative.')
    clean = pd.DataFrame({'Student_ID':np.arange(1,len(students)+1),
        FEATURES[0]:scores[assignments].sum(axis=1)/possible[assignments].sum()*100,
        FEATURES[1]:scores[quizzes].sum(axis=1)/possible[quizzes].sum()*100,
        FEATURES[2]:scores[midterm]/possible[midterm]*100,
        'Final_exam_pct':scores[final]/possible[final]*100})
    if len(clean) < 6:
        raise ValueError('At least six complete records are needed for this demonstration.')
    return clean, {'students':len(clean),'metadata_rows_removed':1,
        'selected_source_columns':selected,'target_column':final,
        'final_exam_possible_points':float(possible[final]),
        'source_file':str(path.name)}

def make_plots(clean, predictions, rows, full_model, out):
    plt.rcParams.update({'font.size':11})
    y=clean.Final_exam_pct.to_numpy()
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,name in zip(axes,['Midterm only','Multiple regression']):
        pred=predictions[name].to_numpy()
        low=min(0,float(pred.min()),float(y.min())); high=max(100,float(pred.max()),float(y.max()))
        ax.scatter(y,pred,color='#257ba0',s=55,edgecolors='white')
        ax.plot([low,high],[low,high],'--',color='#c57437',label='Perfect prediction')
        ax.set(xlabel='Actual final exam (%)',ylabel='Predicted final exam (%)',title=name,xlim=(low,high),ylim=(low,high))
        ax.legend()
    fig.suptitle('Leave-one-out predictions: each student excluded from training')
    fig.tight_layout();fig.savefig(out/'actual_vs_predicted.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5));x=np.arange(len(rows))
    ax.bar(x-.18,[r['MAE'] for r in rows],.36,label='MAE',color='#257ba0')
    ax.bar(x+.18,[r['RMSE'] for r in rows],.36,label='RMSE',color='#c57437')
    ax.set_xticks(x,[r['Model'] for r in rows]);ax.set(ylabel='Percentage points (lower is better)',title='Prediction error on held-out students');ax.legend()
    fig.tight_layout();fig.savefig(out/'model_comparison.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));pred=predictions['Multiple regression'].to_numpy()
    ax.scatter(pred,y-pred,color='#257ba0');ax.axhline(0,color='#c57437',linestyle='--')
    ax.set(xlabel='Predicted final exam (%)',ylabel='Actual minus predicted (percentage points)',title='Multiple regression: held-out residuals')
    fig.tight_layout();fig.savefig(out/'residuals.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));ax.plot(full_model.loss_history_,color='#257ba0')
    ax.set(xlabel='Gradient descent iteration',ylabel='Training mean squared error',title='Full-data fit: optimization, not test performance')
    fig.tight_layout();fig.savefig(out/'training_loss.png',dpi=170);plt.close(fig)

def run(csv_path, out, demo=None, new_student=None):
    out.mkdir(parents=True,exist_ok=True)
    clean,info=load_grades(csv_path)
    X=clean[FEATURES].to_numpy();y=clean.Final_exam_pct.to_numpy()
    clean.to_csv(out/'prepared_grades.csv',index=False)
    predictions=pd.DataFrame({'Student_ID':clean.Student_ID,'Actual_final_exam_pct':y})
    diagnostics={}; rows=[]
    for name,features in [('Midterm only',[2]),('Multiple regression',[0,1,2])]:
        pred,baseline,diag=leave_one_out(X[:,features],y)
        predictions[name]=pred;diagnostics[name]=diag
        rows.append({'Model':name,**regression_metrics(y,pred)})
    predictions['Training-mean baseline']=baseline
    rows.insert(0,{'Model':'Training-mean baseline',**regression_metrics(y,baseline)})
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    predictions.to_csv(out/'predictions.csv',index=False)
    full_model=LinearRegressionGD().fit(X,y)
    summary={'data':info,'evaluation':'Leave-one-out cross-validation; 20 training rows per fold for supplied 21-student file',
        'features':FEATURES,'metrics':rows,'fold_diagnostics':diagnostics,
        'full_data_model':{'intercept':full_model.intercept_,'coefficients':full_model.coef_.tolist(),
            'iterations':full_model.iterations_,'converged':full_model.converged_},
        'settings':{'learning_rate':0.05,'max_iterations':30000,'gradient_tolerance':1e-8},
        'timing_assumption':'Selected input grades available before final exam; confirm with instructor.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    make_plots(clean,predictions,rows,full_model,out)
    print(f'Loaded {len(clean)} students. Removed the points-possible row.')
    print(f'Target: FINAL EXAM percentage (not overall course grade). Exam maximum: {info["final_exam_possible_points"]:g} points.')
    print(f'Evaluation: leave one student out, train on the other {len(clean)-1}, repeat for every student.\n')
    print(pd.DataFrame(rows).to_string(index=False,float_format=lambda v:f'{v:.3f}'))
    print('\nMAE/RMSE: percentage-point errors; smaller is better. R2: higher is better; negative is possible.')
    print('Full-data equation (for future predictions, NOT the cross-validation score):')
    print(f'Final exam % = {full_model.intercept_:.4f}'+''.join(f' {v:+.4f} * {name}' for v,name in zip(full_model.coef_,FEATURES)))
    if not all(d['converged'] for group in diagnostics.values() for d in group) or not full_model.converged_:
        print('WARNING: at least one gradient-descent fit reached the iteration limit.')
    if demo is not None:
        if not 1 <= demo <= len(clean):raise ValueError(f'--demo must be between 1 and {len(clean)}.')
        print('\nHELD-OUT STUDENT DEMO (row-based ID, not an identity):')
        print(clean.iloc[demo-1].to_string());print(predictions.iloc[demo-1].to_string())
    if new_student is not None:
        if not np.isfinite(new_student).all() or min(new_student)<0:
            raise ValueError('Enter three finite, nonnegative percentages.')
        value=float(full_model.predict([new_student])[0])
        print(f'\nNew example: predicted final exam = {value:.2f}% = {value/100*info["final_exam_possible_points"]:.2f} exam points.')
        if value<0 or value>100: print('Prediction is outside 0-100%; linear regression is unbounded. No clipping applied.')
        if np.any(np.array(new_student)<X.min(axis=0)) or np.any(np.array(new_student)>X.max(axis=0)):
            print('At least one input is outside the observed training range (extrapolation).')
    print(f'\nGraphs and tables saved to: {out.resolve()}')
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv',type=Path,default=ROOT/'data/CSC310AnonymizedGrades.csv')
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--demo',type=int,help='Held-out student number, starting at 1')
    parser.add_argument('--predict',nargs=3,type=float,metavar=('ASSIGNMENTS_PCT','QUIZZES_PCT','MIDTERM_PCT'),help='Predict from three percentages using the full-data model')
    args=parser.parse_args();run(args.csv,args.out,args.demo,args.predict)
