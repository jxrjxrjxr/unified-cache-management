"""Frozen 4096-token semantic inputs, paired across the two scheduling modes."""
from pathlib import Path


def case(tokenizer, number, long_prefix, qa=False):
    marker='E006_CONTENT'
    frame=tokenizer.apply_chat_template([{'role':'user','content':marker}],tokenize=False,
                                        add_generation_prompt=True,enable_thinking=False)
    before,after=frame.split(marker)
    encode=lambda s: list(tokenizer.encode(s,add_special_tokens=False))
    prefix_n=3072 if long_prefix else 1024
    contact=['林禾','陈松','李楠','宋岩'][number%4]
    reviewer=['周宁','王岚','赵敏','许晨'][number%4]
    quantity=str(12+number%4*2)
    prefix=f'资料包{number:03d}。本站固定联系人是{contact}。常规巡检日为星期三。\n'
    suffix=f'新增工单{number:03d}：更换滤芯{quantity}件，复核人为{reviewer}，预约在下周二。\n'
    filler='巡检记录：值班员核对设备编号、维护步骤和交接表，按约定时间完成常规检查，填写处理进度并安排后续复核。\n'
    prefix_ids=encode(before)+encode(prefix+filler*300)
    question=('\n请回答固定联系人、滤芯更换数量、复核人，仅输出“联系人，数量，复核人”。' if qa else
              '\n请结合已有资料和新增工单，概括联系安排、维护步骤与交接事项。')
    end=encode(question)+encode(after)
    prompt=prefix_ids[:prefix_n]+encode(suffix+filler*300)[:4096-prefix_n-len(end)]+end
    if len(prompt)!=4096: raise ValueError('Fixture must contain exactly 4096 tokens')
    return {'case_id':f'case-{number:03d}','family':'long_prefix' if long_prefix else 'long_suffix',
            'prefix_tokens':prefix_n,'prompt':prompt,'expected':[contact,quantity,reviewer] if qa else None}


def make_manifest(model):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True,trust_remote_code=False)
    cases=[case(tok,i,i%2==0) for i in range(8)]
    qa=[case(tok,100+i,i==0,True) for i in range(2)]
    if len({tuple(c['prompt'][:128]) for c in cases+qa})!=10:
        raise ValueError('Each fixture needs an independent first cache block')
    return {'input_tokens':4096,'output_tokens':32,'block_size':128,'concurrency':2,
            'formal':cases,'qa':qa,'counts':{'reference':2,'warmup':4,'formal':16,'prefix_prepare':20}}


def schedule(manifest, option):
    order=[('off',manifest['formal'][:4]),('on',manifest['formal'][:4]),
           ('on',manifest['formal'][4:]),('off',manifest['formal'][4:])]
    return [(mode,cases) for mode,cases in order if option=='both' or mode==option]
