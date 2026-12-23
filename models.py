# Speech recognition (Kanaria, CPU) and translation (Hy-MT2 1.8B 4-bit, Apple GPU). Fixed versions, downloaded once.
import hashlib,os,urllib.request
from pathlib import Path
KANARIA='Parakeet-Inc/kanaria','3aa46a13011f357e7acb029e1ab0b4fa0986036a'
HYMT='mlx-community/Hy-MT2-1.8B-4bit','e5c6fe56c7b3bc77fae5ae92db31f2178f1e6912'
VAD='https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx','9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6'
HERE=Path(__file__).resolve().parent
def folder():
    from huggingface_hub import snapshot_download
    k=Path(snapshot_download(KANARIA[0],revision=KANARIA[1],allow_patterns=['onnx/v1_0/encoder.q8.onnx','onnx/v1_0/decoder.onnx','onnx/v1_0/joiner.onnx','onnx/v1_0/tokens.txt']))/'onnx/v1_0'
    m=snapshot_download(HYMT[0],revision=HYMT[1]);v=HERE/'silero_vad.onnx'
    if not v.exists():
        b=urllib.request.urlopen(VAD[0],timeout=60).read()
        if hashlib.sha256(b).hexdigest()!=VAD[1]: raise SystemExit('silero_vad.onnx is not the expected file')
        t=v.with_suffix('.part');t.write_bytes(b);os.replace(t,v)
    return k,m
class Recognizer:
    def __init__(s,threads=4):
        import sherpa_onnx
        k=folder()[0];s.r=sherpa_onnx.OfflineRecognizer.from_transducer(encoder=str(k/'encoder.q8.onnx'),decoder=str(k/'decoder.onnx'),joiner=str(k/'joiner.onnx'),tokens=str(k/'tokens.txt'),num_threads=threads,sample_rate=16000,feature_dim=80,dither=0.0,decoding_method='greedy_search',provider='cpu',model_type='transducer')
    def __call__(s,x):
        q=s.r.create_stream();q.accept_waveform(16000,x);s.r.decode_stream(q);return q.result.text.strip()
class Translator:
    ASK='ranslate the following text into English. Note that you should only output the translated result without any additional explanation:\n\n'
    def __init__(s):
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler
        s.m,s.t=load(folder()[1]);s.greedy=make_sampler(temp=0.0)
    def __call__(s,text,cap=120,ctx=()):
        """ctx: the previous Japanese lines, so that "he" and "it" come out right."""
        from mlx_lm import stream_generate
        ask='\n'.join(ctx)+'\nReferring to the information above, t'+s.ASK if ctx else 'T'+s.ASK
        ids=s.t.apply_chat_template([{'role':'user','content':ask+text}],add_generation_prompt=True)
        return ''.join(r.text for r in stream_generate(s.m,s.t,ids,max_tokens=cap,sampler=s.greedy)).strip()
