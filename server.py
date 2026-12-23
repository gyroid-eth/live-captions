# Japanese speech from a phone or browser -> live English captions. Everything runs in this process.
# No audio or text is written anywhere. Models load on the first phone and leave memory 60 s after the last one.
import asyncio,gc,json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from aiohttp import web,WSMsgType
H=Path(__file__).resolve().parent;os.chdir(H)
PORT=int(os.environ.get('PORT',8911));R=16000;IDLE=60
STEP=.7                            # s between live updates
run=ThreadPoolExecutor(1);kan=mt=None;clients=set();empty=None
def warm():
    global kan,mt
    if mt: return
    from models import Recognizer,Translator
    kan=Recognizer();kan(np.zeros(R,'float32'));m=Translator()
    # Short and long lines, with and without earlier ones: some graphics drivers prepare each size on first use.
    long='来週の打ち合わせは火曜日の午後に変わったので、その前に一度みんなで集まって資料を確認しておきたいと思っています。'
    for q in (('はい',),('こんにちは',long),(long,long,long,long)): m(q[0],120,q[1:])
    mt=m
def cool():
    global kan,mt
    if clients or mt is None: return
    mt.close();kan=mt=None;gc.collect()
def work(x,ctx=()):
    a=time.time();ja=kan(x)
    if not ja: return '','',0
    return ja,mt(ja,min(160,20+2*len(ja)),ctx).replace('\n',' '),round((time.time()-a)*1000)
async def ws(q):
    if q.headers.get('Origin','').split('//')[-1]!=q.headers.get('X-Forwarded-Host',q.host): raise web.HTTPForbidden()
    if len(clients)>=2: raise web.HTTPServiceUnavailable()
    w=web.WebSocketResponse(max_msg_size=1<<16,heartbeat=20);await w.prepare(q);clients.add(w);loop=asyncio.get_running_loop()
    tasks=set()
    try:
        await loop.run_in_executor(run,warm);await w.send_json({'ready':1})
        from cut import Cutter
        cut=Cutter(.4);win=512;rest=np.zeros(0,'float32');past=[];line=0;last=0;busy=False
        async def say(x,i,final):
            nonlocal busy
            try:
                ja,en,ms=await loop.run_in_executor(run,work,x,tuple(past[-3:]) if final else ())
                if final and ja: past.append(ja);del past[:-3]
                if final or (en and i==line): await w.send_json({'i':i,'ja':ja,'en':en,'final':final,'ms':ms})
            except (ConnectionError,RuntimeError): pass
            finally:
                if not final: busy=False
        def go(*a): t=asyncio.create_task(say(*a));tasks.add(t);t.add_done_callback(tasks.discard)
        async for m in w:
            if m.type!=WSMsgType.BINARY: continue
            rest=np.concatenate([rest,np.frombuffer(m.data[:len(m.data)//2*2],'<i2').astype('float32')/32768])
            while len(rest)>=win:
                b,rest=rest[:win],rest[win:];had=bool(cut.live);x=cut.feed(b)
                if x is not None: go(x,line,True)
                if had and not cut.live:
                    if x is None: await w.send_json({'i':line,'ja':'','en':'','final':True,'ms':0})
                    line+=1;last=0
                n=len(cut.live)*win/R
                if cut.live and cut.still<4 and not busy and n-last>=STEP: busy=True;last=n;go(np.concatenate(cut.live),line,False)
    finally:
        clients.discard(w)
        for t in tasks: t.cancel()
    return w
async def tidy(app):
    async def loop():
        global empty
        while True:
            await asyncio.sleep(5)
            if clients or mt is None: empty=None;continue
            empty=empty or time.time()
            if time.time()-empty<=IDLE: continue
            from models import MLX
            if MLX: os.execv(sys.executable,[sys.executable,'-B',str(H/'server.py')])   # MLX gives its memory back only this way
            await asyncio.get_running_loop().run_in_executor(run,cool)
    t=asyncio.create_task(loop());yield;t.cancel()
async def state(q): return web.json_response({'loaded':mt is not None,'phones':len(clients)})
def page(n,t):
    async def f(q): return web.Response(text=(H/n).read_text('utf-8'),content_type=t,headers={'Cache-Control':'no-store'})
    return f
app=web.Application();app.cleanup_ctx.append(tidy)
app.add_routes([web.get('/',page('index.html','text/html')),web.get('/mic.js',page('mic.js','text/javascript')),web.get('/ws',ws),web.get('/state',state)])
if __name__=='__main__':
    from models import MLX,folder,server_program
    if not MLX: server_program()
    folder()   # first run: download the models before saying we are ready
    print(f'Open http://localhost:{PORT} on this computer. For a phone, see README.md.',flush=True)
    web.run_app(app,host='127.0.0.1',port=PORT,access_log=None,print=None)
