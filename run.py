import os
import json
import argparse

from tot.tasks import get_task
from tot.methods.bfs import solve, naive_solve
from tot.models import qwen_usage
from tot.qwen import DEFAULT_MODEL_ALIAS, format_model_table, resolve_model, slugify_model

def run(args):
    model = resolve_model(args.model)
    args.model = model.model_id
    args.backend = model.model_id  # compatibility for older code paths
    task = get_task(args.task)
    logs, cnt_avg, cnt_any = [], 0, 0
    model_slug = slugify_model(model.alias if model.alias != model.model_id else model.model_id)
    if args.naive_run:
        file = f'./logs/{args.task}/{model_slug}_{args.temperature}_naive_{args.prompt_sample}_sample_{args.n_generate_sample}_start{args.task_start_index}_end{args.task_end_index}.json'
    else:
        file = f'./logs/{args.task}/{model_slug}_{args.temperature}_{args.method_generate}{args.n_generate_sample}_{args.method_evaluate}{args.n_evaluate_sample}_{args.method_select}{args.n_select_sample}_start{args.task_start_index}_end{args.task_end_index}.json'
    os.makedirs(os.path.dirname(file), exist_ok=True)

    for i in range(args.task_start_index, args.task_end_index):
        # solve
        if args.naive_run:
            ys, info = naive_solve(args, task, i) 
        else:
            ys, info = solve(args, task, i)

        # log
        infos = [task.test_output(i, y) for y in ys]
        info.update({'idx': i, 'model': model.model_id, 'ys': ys, 'infos': infos, 'usage_so_far': qwen_usage()})
        logs.append(info)
        with open(file, 'w') as f:
            json.dump(logs, f, indent=4)
        
        # log main metric
        accs = [info['r'] for info in infos]
        cnt_avg += sum(accs) / len(accs)
        cnt_any += any(accs)
        print(i, 'sum(accs)', sum(accs), 'cnt_avg', cnt_avg, 'cnt_any', cnt_any, '\n')
    
    n = args.task_end_index - args.task_start_index
    print(cnt_avg / n, cnt_any / n)
    print('usage_so_far', qwen_usage())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', '--backend', dest='model', type=str, default=DEFAULT_MODEL_ALIAS,
                        help='Qwen alias from --list_models or a full served model id')
    parser.add_argument('--list_models', '--list-qwen-models', action='store_true',
                        help='print bundled Qwen aliases and exit')
    parser.add_argument('--temperature', type=float, default=0.7)

    parser.add_argument('--task', type=str, choices=['game24', 'text', 'crosswords'])
    parser.add_argument('--task_start_index', type=int, default=900)
    parser.add_argument('--task_end_index', type=int, default=1000)

    parser.add_argument('--naive_run', action='store_true')
    parser.add_argument('--prompt_sample', type=str, choices=['standard', 'cot'])  # only used when method_generate = sample, or naive_run

    parser.add_argument('--method_generate', type=str, choices=['sample', 'propose'])
    parser.add_argument('--method_evaluate', type=str, choices=['value', 'vote'])
    parser.add_argument('--method_select', type=str, choices=['sample', 'greedy'], default='greedy')
    parser.add_argument('--n_generate_sample', type=int, default=1)  # only thing needed if naive_run
    parser.add_argument('--n_evaluate_sample', type=int, default=1)
    parser.add_argument('--n_select_sample', type=int, default=1)

    args = parser.parse_args()
    if args.list_models:
        print(format_model_table())
        raise SystemExit(0)
    if args.task is None:
        parser.error('--task is required unless --list_models is used')
    return args


if __name__ == '__main__':
    args = parse_args()
    print(args)
    run(args)
