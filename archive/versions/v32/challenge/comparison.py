"""Join completed P0 model reports without further inference."""
import argparse
import json
from pathlib import Path


def compare(root):
    report_files=[root/name/'report.json' for name in ('deepseek','qwen','qwen-no-reasoning-param')
                  if (root/name/'report.json').exists()]
    if not report_files:return None
    reports=[json.loads(p.read_text()) for p in report_files]
    configs=[json.loads((p.parent/'config.json').read_text()) for p in report_files]
    signatures={(c['sample'],c['input_sha256'],c['dataset_manifest_sha256'],tuple(c['case_ids'])) for c in configs}
    if len(signatures)!=1:raise ValueError('Cannot compare different cohorts or label versions')
    result={'comparison':'P0 only; fixed profiles, no model selection by observed errors','models':{},'paired_documents':[]}
    lines=['# P0: первичные экстракторы на общем dev','','Смысловые метрики с нерешёнными свободными ответами представлены границами; невыдачи остаются в полном плане.','',
           '| Модель | Документы: корректно / план | Нерешено | Поля: корректно | Available / ожидаемые документы | Ошибок среди available | HTTP | Input / Output | Известная стоимость ₽ | Wall с |',
           '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in reports:
        m=r['metrics']['metrics'];s=m['semantic'];g=r['groups']['all'];u=r['usage']
        entry={'semantic':s,'availability':{k:v for k,v in g.items() if k!='quality'},'usage':u,'known_cost_rub':r['usage_cost_rub'],'unpriced_responses':r['responses_without_cost'],'active_wall_seconds':r['active_wall_seconds']}
        result['models'][r['model']]=entry
        lines.append(f"| {r['model']} | {s['documents_correct']}/{m['total_cases']} | {s['documents_unresolved']} | {s['fields_correct']} | {g['available_candidates']}/{g['expected_supported_documents']} | {g['confirmed_semantic_errors_among_available']} | {u.get('http_attempts',0)} | {u.get('prompt_tokens',0)} / {u.get('completion_tokens',0)} | {r['usage_cost_rub']} | {r['active_wall_seconds']:.2f} |")
    if len(reports)==2:
        a,b=[r['metrics']['correctness']['semantic'] for r in reports]
        if a.keys()!=b.keys():raise ValueError('Nonpaired reports')
        for cid in a:result['paired_documents'].append({'case_id':cid,'deepseek_correct':a[cid],'qwen_correct':b[cid]})
    (root/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (root/'comparison.md').write_text('\n'.join(lines)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args();compare(a.run)

if __name__=='__main__':main()
