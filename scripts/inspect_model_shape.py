"""Read benchmark geometry from the pinned text configuration without loading weights."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flashdecoding.io import check_output
from flashdecoding.models import head_dim, full_attention_layers


def main():
    from transformers import AutoConfig
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--revision',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    c=AutoConfig.from_pretrained(a.model,revision=a.revision)
    c=getattr(c,'text_config',c)
    shape=dict(model=a.model,revision=a.revision,heads_q=c.num_attention_heads,
               heads_kv=c.num_key_value_heads,head_dim=head_dim(c),
               full_attention_layers=full_attention_layers(c),max_position_embeddings=c.max_position_embeddings)
    check_output(a.out,a.overwrite).write_text(json.dumps(shape,indent=2)+'\n')
    print(json.dumps(shape,indent=2))


if __name__=='__main__':main()
