#pragma once
static const char viewer[] = R"HTML(<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESP32 live camera</title><style>
*{box-sizing:border-box}body{background:#0e1720;color:#f4f6fa;font:16px system-ui,sans-serif;max-width:1000px;margin:auto;padding:20px}h1{font-size:1.5rem}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(240px,100%),1fr));gap:16px}figure{margin:0}figcaption{margin-bottom:6px}
canvas{width:100%;background:#222;image-rendering:pixelated}output{display:block;color:#95e6c8;margin:16px 0;font-variant-numeric:tabular-nums}#status{overflow-wrap:anywhere}
</style><h1>ESP32 live camera</h1><main>
<figure><figcaption>Camera · grayscale</figcaption><canvas width="160" height="120"></canvas></figure>
<figure><figcaption>Sobel + Otsu · edges</figcaption><canvas width="160" height="120"></canvas></figure>
</main><output id="stats"></output><p id="status">Connecting to camera…</p>
<script>
const n=160*120, views=[...document.querySelectorAll('canvas')].map(c=>c.getContext('2d'));
const images=views.map(ctx=>ctx.createImageData(160,120));
const statusLine=document.getElementById('status'), stats=document.getElementById('stats');
let prev=0, gaps=[], processing=0;
function render(data){
  if(data.length!==n+n/8)throw Error('Incomplete frame');
  for(let i=0;i<n;i++){
    const edge=((data[n+(i>>3)]>>(i&7))&1)*255;
    for(let k=0;k<2;k++){
      const buf=images[k].data, pos=i*4, v=k?edge:data[i];
      buf[pos]=buf[pos+1]=buf[pos+2]=v; buf[pos+3]=255;
    }
  }
  views.forEach((ctx,k)=>ctx.putImageData(images[k],0,0));
}
function summary(){
  if(!gaps.length)return;
  const mean=gaps.reduce((a,b)=>a+b,0)/gaps.length;
  stats.textContent='Display '+(1000/mean).toFixed(1)+' FPS   ·   Longest gap (last 30 intervals) '+Math.round(Math.max(...gaps))+' ms   ·   ESP processing '+processing.toFixed(1)+' ms';
}
async function poll(){
  const ctl=new AbortController(), timeout=setTimeout(()=>ctl.abort(),5000);
  let retry=0;
  try{
    const reply=await fetch('/frame',{cache:'no-store',signal:ctl.signal});
    if(!reply.ok)throw Error(await reply.text());
    const data=new Uint8Array(await reply.arrayBuffer());
    await new Promise(resolve=>requestAnimationFrame(resolve));
    render(data); const now=performance.now();
    if(prev){gaps.push(now-prev); if(gaps.length>30)gaps.shift();}
    prev=now; processing=Number(reply.headers.get('X-Processing-Us'))/1000;
    summary();statusLine.textContent='Live';
  }catch(error){statusLine.textContent=error.message+' · retrying';retry=500;}
  finally{clearTimeout(timeout);setTimeout(poll,retry);}
}
setInterval(()=>{if(prev && performance.now()-prev>1000 && statusLine.textContent.startsWith('Live'))
  statusLine.textContent='Live · waiting '+((performance.now()-prev)/1000).toFixed(1)+' s for next frame';},250);
poll();
</script></html>)HTML";
