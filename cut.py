# Decides where a line ends. Silero says whether anyone is speaking; the level finds the pause, because Silero lingers in noise.
import numpy as np,sherpa_onnx as s
R=16000;W=512
class Cutter:
    def __init__(o,quiet=.45,longest=12,least=.25,drop=14):
        c=s.VadModelConfig();v=c.silero_vad;v.model='silero_vad.onnx';v.threshold=.6;v.min_silence_duration=.1;v.min_speech_duration=.1;v.max_speech_duration=60;c.sample_rate=R
        o.v=s.VoiceActivityDetector(c,buffer_size_in_seconds=90);o.q,o.L,o.least,o.drop=quiet,longest,least,drop;o.pre=[];o.live=[];o.still=0;o.said=0;o.top=-90;o.hist=[]
    def feed(o,b):
        """One 512-sample block in; the finished line (samples) or None out."""
        o.v.accept_waveform(b)
        while not o.v.empty():o.v.pop()
        sp=o.v.is_speech_detected();db=20*np.log10(float(np.sqrt(np.mean(b*b)))+1e-7);o.hist=(o.hist+[db]*int(db>-100))[-190:];floor=np.percentile(o.hist,8) if o.hist else -90
        if not o.live:
            o.pre=(o.pre+[b])[-20:]
            if not sp or db<floor+5 and len(o.hist)>30:return
            o.live=o.pre;o.pre=[];o.still=o.said=0;o.top=db;return
        o.live.append(b);o.top=max(db,o.top-.12)
        low=not sp and db<o.top-9 or db<max(o.top-o.drop*1.6,min(floor+5,o.top-o.drop*.55))
        o.still=o.still+1 if low else 0;o.said+=not low;n=len(o.live)*W/R
        if o.still*W/R>=o.q or n>=o.L or n>=o.L*.6 and o.still*W/R>=.16:
            x=np.concatenate(o.live);k=o.said*W/R;o.live=[];o.pre=[b];return x if k>=o.least else None
