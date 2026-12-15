"""Reproduce representation/validity diagnostics from evaluated row-level CSVs."""
import argparse
from pathlib import Path
import pandas as pd

KGS = {'kwg','enslaved','currkg','gmo','core_scholar_rich'}
MODELS = {'gemini-2.5-pro':'Gemini 2.5 Pro','gpt-6-luna':'GPT-6 Luna','gpt-6-sol':'GPT-6 Sol','gpt-oss-120b':'GPT-OSS 120B','mistral-small-4-final-latest':'Mistral Small 4','qwen3.8-27b-bf16':'Qwen 3.8 27B'}

def classify(value, task):
    if pd.isna(value) or value == 'invalid_prediction':
        return 'invalid_prediction'
    if value == 'no_kg':
        return 'abstention'
    kgs = {x.strip() for x in str(value).split(',')}
    if not kgs or not kgs <= KGS:
        return 'unrecognized_label'
    if task == 'single' and len(kgs) > 1:
        return 'multiple_kgs_in_single_task'
    return 'valid_selection'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--single',type=Path,required=True)
    p.add_argument('--multi',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('analysis'))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    frames=[]
    for task,path in [('single',args.single),('multi',args.multi)]:
        d=pd.read_csv(path)
        d['task']=task
        d['output_type']=d.got.map(lambda x:classify(x,task))
        d['invalid_explicit']=d.output_type.eq('invalid_prediction')
        d['multiple_single']=d.output_type.eq('multiple_kgs_in_single_task')
        d['unrecognized_label']=d.output_type.eq('unrecognized_label')
        d['invalid_any']=d.invalid_explicit|d.multiple_single|d.unrecognized_label
        d['abstention']=d.output_type.eq('abstention')
        d['correct_valid']=d.exact_match.eq(1)&~d.invalid_any
        d['answerable'] = d.expected_class.ne('no_kg') if task=='single' else True
        d['correct_answerable'] = d.answerable & d.exact_match.eq(1)
        d['correct_reject'] = ~d.answerable & d.abstention
        d['false_valid_selection'] = ~d.answerable & d.output_type.eq('valid_selection')
        if task=='single':
            assert (d.invalid_any == d.predicted_class.eq('invalid_prediction')).all()
        frames.append(d)
    rows=pd.concat(frames,ignore_index=True)
    def summarize(keys,name):
        g=rows.groupby(keys,dropna=False).agg(
          n=('exact_match','size'),correct=('exact_match','sum'),
          invalid_prediction=('invalid_explicit','sum'),multiple_kgs_in_single_task=('multiple_single','sum'),
          unrecognized_label=('unrecognized_label','sum'),invalid_any=('invalid_any','sum'),
          abstention=('abstention','sum'),correct_valid=('correct_valid','sum'),
          answerable_n=('answerable','sum'),correct_answerable=('correct_answerable','sum'),
          no_match_correct_reject=('correct_reject','sum'),no_match_false_valid_selection=('false_valid_selection','sum')).reset_index()
        g['valid_n']=g.n-g.invalid_any
        g['no_match_n']=g.n-g.answerable_n
        for new,num,den in [('accuracy','correct','n'),('invalid_rate','invalid_any','n'),
            ('explicit_invalid_rate','invalid_prediction','n'),('valid_output_accuracy','correct_valid','valid_n'),
            ('answerable_accuracy','correct_answerable','answerable_n'),('rejection_recall','no_match_correct_reject','no_match_n'),
            ('false_valid_selection_rate','no_match_false_valid_selection','no_match_n')]:
            g[new]=g[num]/g[den].replace(0,float('nan'))
        g.to_csv(args.out/name,index=False,float_format='%.8f')
        return g
    summarize(['task','model','representation'],'model_representation_metrics.csv')
    summarize(['task','model','representation','prompt_type','temperature_label'],'model_representation_prompt_temperature_metrics.csv')
    summarize(['task','representation'],'representation_metrics.csv')
    rows.groupby(['task','model','representation','output_type']).size().rename('n').reset_index().to_csv(args.out/'output_type_counts.csv',index=False)
    print(rows.groupby(['task','output_type']).size())
if __name__=='__main__':main()
