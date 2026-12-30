import {useEffect, useState} from "react"
import {createRoot} from "react-dom/client"
import {View, unpack, type World} from "./view"
import "./style.css"

type Entry = {id:string,rule:string,seed:number}
type Job = {id:number,rule:string,seed:number,tick:number,state:string,tier:string|null,report:{period:number|null}|null}
const samples=[["orbit","週期 30"],["control","對照組"],["volume","3D 網格"],["field","連續場"],["graph","圖結構"]]
async function get(url:string,signal?:AbortSignal){
  const res=await fetch(url,{signal})
  if(!res.ok)throw Error(String(res.status))
  return res.json()
}

function Observer({world}:{world:World}){
  const [tick,T]=useState(16),[play,P]=useState(false),[speed,F]=useState(6),[diff,D]=useState(true)
  const end=world.size-1
  useEffect(()=>{
    if(!play)return
    if(tick===end){P(false);return}
    const id=setTimeout(()=>T(t=>t+1),1000/speed)
    return ()=>clearTimeout(id)
  },[play,speed,tick,end])
  function seek(t:number){P(false);T(Math.max(0,Math.min(end,t)))}
  const frame=world.frames[tick], ref=world.frames[16]
  const changes=frame.reduce((sum,n,i)=>sum+Number(n!==ref[i]),0)
  const average=frame.reduce((s,v)=>s+v,0)/frame.length/(world.kind==="field"?255:1)
  return <div className="layout">
    <section className="panel screen">
      <div className="row spread title"><h2>{world.rule}</h2><code>SEED {world.seed}　/　{world.shape.join(" × ")}</code></div>
      <View world={world} tick={tick} diff={diff}/>
      <div className="timeline">
        <div className="row spread"><span>第 <b data-testid="tick">{tick}</b> 步 <span className="muted">／ {end}</span></span>
          <div className="row">
            <button onClick={()=>seek(16)}>第 16 步</button>
            <button onClick={()=>seek(46)}>第 46 步</button>
          </div>
        </div>
        <input type="range" aria-label="回放時間軸" min="0" max={end} value={tick} onChange={e=>seek(+e.target.value)}/>
        <div className="row">
          <button aria-label="回到起點" onClick={()=>seek(0)}>↺</button>
          <button disabled={!tick} onClick={()=>seek(tick-1)}>上一步</button>
          <button className="primary" onClick={()=>{if(tick===end)T(0);P(!play)}}>{play?"暫停":"播放"}</button>
          <button disabled={tick===end} onClick={()=>seek(tick+1)}>下一步</button>
          <select aria-label="播放速度" value={speed} onChange={e=>F(+e.target.value)}>
            {[1,3,6,12,24].map(n=><option key={n} value={n}>{n} 步 / 秒</option>)}
          </select>
        </div>
      </div>
    </section>
    <aside>
      <section className="panel details">
        <small>01　/　狀態比對</small>
        <h3>與第 16 步的差異</h3>
        <div className="value" data-testid="difference">{changes.toLocaleString("en-US")} <span> / {frame.length.toLocaleString("en-US")}</span></div>
        <label><input type="checkbox" checked={diff} onChange={e=>D(e.target.checked)}/> 標記差異</label>
        <dl><dt>{world.kind==="field"?"平均場強":"開啟比例"}</dt><dd>{(average*100).toFixed(2)}%</dd>
          <dt>完整軌跡週期</dt><dd>{world.stats.period??"未檢出"}</dd></dl>
        {world.kind==="field"&&<p>畫面與差異採 8 位元顯示值，週期比對使用原始浮點值。</p>}
      </section>
      <section className="panel details">
        <small>02　/　研究筆記</small><h3>第 0–256 步</h3>
        <p>{world.card}</p><code>規則分析 · 離線</code>
      </section>
    </aside>
  </div>
}

function App(){
  const [id,I]=useState("orbit"),[world,W]=useState<World|null>(null),[items,L]=useState<Entry[]>([])
  const [jobs,J]=useState<Job[]>([]),[error,E]=useState(false),[offline,Q]=useState(false)
  useEffect(()=>{
    get("/api/catalog").then(L).catch(()=>E(true))
    const refresh=()=>get("/api/jobs").then(j=>{J(j);Q(false)}).catch(()=>Q(true))
    refresh()
    const h=setInterval(refresh,5000)
    return ()=>clearInterval(h)
  },[])
  useEffect(()=>{
    const c=new AbortController()
    E(false);W(null)
    get("/api/worlds/"+id,c.signal).then(data=>{if(!c.signal.aborted)W(unpack(data))})
      .catch(()=>{if(!c.signal.aborted)E(true)})
    return ()=>c.abort()
  },[id])
  return <main>
    <header className="row spread">
      <div className="row"><i className="mark"/><strong>UniverseLab</strong><span className="muted">宇宙觀測站</span></div>
      <small>●　唯讀觀察　 /　 v0.1</small>
    </header>
    <nav className="row">
      {samples.map(([k,t])=><button key={k} aria-pressed={id===k} onClick={()=>I(k)}>{t}</button>)}
      <select aria-label="先導案例" value={id.startsWith("p")?id:""} onChange={e=>I(e.target.value)}>
        <option disabled value="">先導資料集 · 640</option>
        {items.slice(5).map(i=><option value={i.id} key={i.id}>{i.id}　{i.rule} · {i.seed}</option>)}
      </select>
    </nav>
    {error?<p role="alert">讀取失敗，請確認本機服務正在執行並重新整理。</p>:
      world?<Observer key={id} world={world}/>:<p>正在重演軌跡…</p>}
    <section className="runs"><div className="row spread"><h2>背景探索</h2><code>最新 30 筆 · 每 5 秒更新</code></div>
      {offline?<p>連線中斷</p>:!jobs.length?<p>尚無紀錄。僅觀察模式不會產生新任務。</p>:
       <div className="scroll">{jobs.map(job=><button disabled={job.state!=="done"} key={job.id}
        aria-pressed={id==="job-"+job.id} onClick={()=>{I("job-"+job.id);window.scrollTo(0,0)}}>
        <small>#{job.id}　·　{job.tier?("保存 "+job.tier):job.tick+"/256"}</small>
        <div>{job.rule}</div><code>SEED {job.seed}</code>
        <p>{job.report?(job.report.period?"週期 "+job.report.period:"未檢出週期"):"運算排隊中"}</p></button>)}</div>}
    </section>
  </main>
}
createRoot(document.getElementById("root")!).render(<App/>)
