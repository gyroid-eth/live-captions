# Speech recognition (Kanaria, CPU) and translation (Hy-MT2 1.8B 4-bit, GPU). Fixed versions, downloaded once.
# The translation runs on MLX on a Mac with Apple silicon, and on llama.cpp everywhere else.
import atexit,hashlib,json,os,platform,shutil,subprocess,time,urllib.request
from pathlib import Path
KANARIA='Parakeet-Inc/kanaria','3aa46a13011f357e7acb029e1ab0b4fa0986036a'
HYMT='mlx-community/Hy-MT2-1.8B-4bit','e5c6fe56c7b3bc77fae5ae92db31f2178f1e6912'
GGUF='tencent/Hy-MT2-1.8B-GGUF','6c541cd9ceb0f6ae60efb2c29fb597a498203db1','Hy-MT2-1.8B-Q4_K_M.gguf'
MLX=platform.system()=='Darwin' and platform.machine()=='arm64'
LLAMA_PORT=int(os.environ.get('LLAMA_PORT',8912))
VAD='https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx','9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6'
HERE=Path(__file__).resolve().parent
def folder():
    from huggingface_hub import hf_hub_download,snapshot_download
    k=Path(snapshot_download(KANARIA[0],revision=KANARIA[1],allow_patterns=['onnx/v1_0/encoder.q8.onnx','onnx/v1_0/decoder.onnx','onnx/v1_0/joiner.onnx','onnx/v1_0/tokens.txt']))/'onnx/v1_0'
    m=snapshot_download(HYMT[0],revision=HYMT[1]) if MLX else hf_hub_download(GGUF[0],GGUF[2],revision=GGUF[1]);v=HERE/'silero_vad.onnx'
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
ASK='ranslate the following text into English. Note that you should only output the translated result without any additional explanation:\n\n'
def ask(text,ctx):
    """ctx: the previous Japanese lines, so that "he" and "it" come out right."""
    return ('\n'.join(ctx)+'\nReferring to the information above, t' if ctx else 'T')+ASK+text
class MlxTranslator:
    def __init__(s):
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler
        s.m,s.t=load(folder()[1]);s.greedy=make_sampler(temp=0.0)
    def __call__(s,text,cap=120,ctx=()):
        from mlx_lm import stream_generate
        ids=s.t.apply_chat_template([{'role':'user','content':ask(text,ctx)}],add_generation_prompt=True)
        return ''.join(r.text for r in stream_generate(s.m,s.t,ids,max_tokens=cap,sampler=s.greedy)).strip()
    def close(s): pass
class LlamaTranslator:
    """Starts llama-server on this computer only, and stops it again."""
    URL=f'http://127.0.0.1:{LLAMA_PORT}'
    def __init__(s):
        s.p=subprocess.Popen([server_program(),'-m',str(folder()[1]),'--jinja','-ngl','99','-c','2048','-np','1','-t','4','--host','127.0.0.1','--port',str(LLAMA_PORT)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        atexit.register(s.close);end=time.time()+120
        while True:
            if s.p.poll() is not None: raise RuntimeError('llama-server stopped. Run it by hand to see why, see README.md.')
            try: urllib.request.urlopen(s.URL+'/health',timeout=2).read();return
            except OSError:
                if time.time()>end: s.close();raise RuntimeError('llama-server did not become ready')
                time.sleep(.2)
    def __call__(s,text,cap=120,ctx=()):
        b=json.dumps({'messages':[{'role':'user','content':ask(text,ctx)}],'temperature':0,'max_tokens':cap}).encode()
        q=urllib.request.Request(s.URL+'/v1/chat/completions',b,{'Content-Type':'application/json'})
        return json.load(urllib.request.urlopen(q,timeout=60))['choices'][0]['message']['content'].strip()
    def close(s):
        if s.p.poll() is None: s.p.terminate();s.p.wait(10)
def server_program():
    p=os.environ.get('LLAMA_SERVER') or shutil.which('llama-server')
    if not p: raise SystemExit('llama-server was not found. Install llama.cpp first, see README.md.')
    return p
Translator=MlxTranslator if MLX else LlamaTranslator
