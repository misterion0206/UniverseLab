import {useEffect, useState} from "react"
import {clock, fileUrl, get, usePoll, why} from "./api"
import {Pane, sourceId, type Report, type Source} from "./pane"

const SAMPLES=[["orbit","週期 30"],["control","對照組"],["volume","3D 網格"],["field","連續場"],["graph","圖結構"]]
const CASE_STATE:Record<string,string>={published:"已公布",recorded:"已觀測未公布",missing:"缺失",unobserved:"尚未觀測"}

function Cases({open}:{open:(s:Source,add:boolean)=>void}){
  const list=usePoll<any[]>("/api/history/experiments",10000)
  const [picked,N]=useState(""),[find,F]=useState(""),[cases,C]=useState<any[]>([]),[key,K]=useState("")
  const [after,A]=useState(""),[error,E]=useState<string|null>(null),[follow,W]=useState(false)
  const [busy,B]=useState(false)
  // The default is worked out, never stored. Storing it late could overwrite a choice made meanwhile.
  const name=picked||(list.data?.length?list.data[list.data.length-1].id:"")
  const chosen=list.data?.find(e=>e.id===name)
  useEffect(()=>{A("")},[name,find])
  useEffect(()=>{
    if(!name)return
    const c=new AbortController()
    C([]);K("");E(null);B(true)
    get(`/api/history/experiments/${name}?find=${encodeURIComponent(find)}&after=${encodeURIComponent(after)}`,c.signal)
      .then(rows=>{C(rows);K(rows.find((r:any)=>r.status!=="unobserved")?.key??"")})
      .catch(e=>{if(!c.signal.aborted)E(why(e))})
      .finally(()=>{if(!c.signal.aborted)B(false)})
    return ()=>c.abort()
  },[name,find,after,chosen?.ledger?.observed])
  const latest=chosen?.ledger?.latest
  useEffect(()=>{if(follow&&latest)open({type:"history",source:name,key:latest,variant:0},false)},[follow,latest])
  const pick=(add:boolean)=>open({type:"history",source:name,key,variant:0},add)
  return <section className="panel picker" aria-label="研究案例">
    <h3>研究案例（由實驗檔案自動找出）</h3>
    <div className="row">
      <select aria-label="實驗" value={name} onChange={e=>N(e.target.value)}>
        {list.data?.map(e=><option key={e.id} value={e.id}>{e.id}　{e.cases??"?"} 個案例</option>)}
      </select>
      <input type="search" aria-label="搜尋案例" placeholder="案例、規則或種子" value={find} onChange={e=>F(e.target.value)}/>
      <select aria-label="案例" value={key} onChange={e=>K(e.target.value)}>
        {!cases.length&&<option value="">{busy?"讀取中":error?"讀取失敗":"沒有符合的案例"}</option>}
        {cases.map(c=><option key={c.key} value={c.key} disabled={c.status==="unobserved"}>
          {c.key}　{CASE_STATE[c.status]}{c.first_repeat?`　第 ${c.first_repeat} 步重複`:""}</option>)}
      </select>
      <button disabled={cases.length<30} onClick={()=>A(cases[cases.length-1].key)}>下 30 筆</button>
      {after&&<button onClick={()=>A("")}>回第一頁</button>}
      <button className="primary" disabled={!key} onClick={()=>pick(false)}>觀看</button>
      <button disabled={!key} onClick={()=>pick(true)}>加入比較</button>
    </div>
    {(error||list.error)&&<p role="alert">{error||list.error}</p>}
    {chosen&&!chosen.replayable&&<p className="note">無法重建這個實驗的案例清單：{chosen.reason}</p>}
    {chosen?.table&&<p className="note">公開表 <a href={fileUrl(chosen.table)}>{chosen.table}</a>，{chosen.published} 列。</p>}
    {chosen?.ledger&&<p className="note">{chosen.ledger.readable
      ?<>本機帳本：已觀測 {chosen.ledger.observed}、已查證 {chosen.ledger.verified}，最後寫入 {clock(chosen.ledger.written*1000)}。（<a href={"/api/history/ledger?name="+name}>帳本摘要</a>）
        <label><input type="checkbox" checked={follow} onChange={e=>W(e.target.checked)}/> 跟隨最新完成的案例</label></>
      :"本機帳本暫時讀不到，進度未知。"}</p>}
  </section>
}

function Runs({open}:{open:(s:Source,add:boolean)=>void}){
  const [engine,G]=useState("")
  const runs=usePoll<any[]>("/api/history/runs"+(engine?"?engine="+encodeURIComponent(engine):""),5000)
  return <section className="panel picker" aria-label="長期觀測紀錄">
    <div className="row spread"><h3>長期觀測紀錄</h3>
      <input type="search" aria-label="依引擎版本篩選" placeholder="引擎版本" value={engine} onChange={e=>G(e.target.value)}/></div>
    {runs.error?<p role="alert">{runs.error}</p>:!runs.data?<p>讀取中…</p>:!runs.data.length?<p className="note">尚無紀錄。</p>:
      <div className="scroll">{runs.data.map(r=><div className="card" key={r.job}>
        <small>{r.job}</small><div>引擎 {r.engine}　種子 {r.seed}</div><code>第 {r.tick} 步</code>
        <div className="row"><button onClick={()=>open({type:"history",source:"runs",key:r.job,variant:0},false)}>觀看</button>
        <button onClick={()=>open({type:"history",source:"runs",key:r.job,variant:0},true)}>加入比較</button></div>
      </div>)}</div>}
  </section>
}

export function Observe(){
  const [panes,P]=useState<Source[]>([{type:"classic",id:"orbit"}])
  const [tick,T]=useState(16),[play,Y]=useState(false),[paused,Q]=useState(false),[speed,F]=useState(6)
  const [diff,D]=useState(true),[anchor,A]=useState(16),[initial,I]=useState(false),[follow,W]=useState(false)
  const [reports,R]=useState<Record<string,Report>>({})
  const catalog=usePoll<any[]>("/api/catalog",0), jobs=usePoll<any[]>("/api/jobs",5000)
  const ids=panes.map((p,i)=>i+" "+sourceId(p))
  const known=ids.map(i=>reports[i]).filter(Boolean)
  const end=known.length?Math.max(...known.map(r=>r.end)):0
  const ready=known.length===ids.length&&known.every(r=>r.ready)
  const here=known.length===ids.length?Math.min(tick,end):tick
  const live=known.some(r=>r.advancing)
  const following=panes.some(p=>p.type==="history"&&p.source==="runs")  // Only a run can move.
  useEffect(()=>{if(follow&&known.length)T(end)},[follow,end])
  useEffect(()=>{
    if(!play||!ready)return
    if(here>=end){Y(false);return}
    const id=setTimeout(()=>T(here+1),1000/speed)
    return ()=>clearTimeout(id)
  },[play,ready,speed,here,end])
  const seek=(t:number)=>{Y(false);W(false);T(Math.max(0,Math.min(end,t||0)))}
  function open(source:Source,add:boolean){
    Y(false);Q(false)
    if(add&&panes.length<4){P([...panes,source]);return}
    if(add)return
    P([source]);T(t=>source.type==="classic"?16:t);A(16)
  }
  const report=(id:string,r:Report)=>R(all=>({...all,[id]:r}))
  const pilot=panes.length===1&&panes[0].type==="classic"?panes[0].id:""
  return <>
    <nav className="row" aria-label="展示世界">
      {SAMPLES.map(([k,t])=><button key={k} aria-pressed={pilot===k}
        onClick={()=>open({type:"classic",id:k},false)}>{t}</button>)}
      <select aria-label="先導案例" value={pilot.startsWith("p")?pilot:""}
        onChange={e=>open({type:"classic",id:e.target.value},false)}>
        <option disabled value="">先導資料集</option>
        {catalog.data?.slice(5).map(i=><option value={i.id} key={i.id}>{i.id}　{i.rule} · {i.seed}</option>)}
      </select>
      <select aria-label="加入展示世界比較" value="" disabled={panes.length>=4}
        onChange={e=>open({type:"classic",id:e.target.value},true)}>
        <option disabled value="">加入比較…</option>
        {SAMPLES.map(([k,t])=><option key={k} value={k}>{t}</option>)}
      </select>
    </nav>

    <div className={"panes"+(panes.length===1?" one":"")}>
      {panes.map((s,i)=><Pane key={ids[i]} id={ids[i]} source={s} tick={here} anchor={anchor} diff={diff}
        initial={initial} onReport={report}
        onRemove={panes.length>1?()=>{Y(false);P(panes.filter((_,j)=>j!==i))}:undefined}
        onVariant={v=>P(panes.map((p,j)=>j===i&&p.type==="history"?{...p,variant:v}:p))}/>)}
    </div>

    <section className="panel timeline" aria-label="觀看控制">
      <div className="row spread"><span>第 <b data-testid="tick">{here}</b> 步 <span className="muted">／ {end}</span></span>
        <span className="muted" data-testid="live">{live?(follow?"即時跟隨中":"世界正在前進，你在看過去"):follow?"跟隨中，目前沒有前進":"歷史回放"}</span>
        <div className="row">
          <button disabled={end<16} onClick={()=>seek(16)}>第 16 步</button>
          <button disabled={end<46} onClick={()=>seek(46)}>第 46 步</button>
        </div>
      </div>
      <input type="range" aria-label="回放時間軸" min="0" max={end} value={here} onChange={e=>seek(+e.target.value)}/>
      <div className="row">
        <button aria-label="回到起點" onClick={()=>seek(0)}>↺</button>
        <button disabled={!here} onClick={()=>seek(here-1)}>上一步</button>
        <button className="primary" onClick={()=>{
          if(play){Y(false);W(false);Q(true);return}
          if(follow){W(false);Q(true);return}
          if(here>=end)T(0);Q(false);Y(true)}}>
          {play||follow?"暫停觀看":paused?"繼續觀看":"播放"}</button>
        <button disabled={here>=end} onClick={()=>seek(here+1)}>下一步</button>
        <button onClick={()=>{Y(false);Q(false);W(following);T(end)}}>回到最新</button>
        <label>跳到 <input type="number" aria-label="跳到步數" min="0" max={end} value={here}
          onChange={e=>seek(+e.target.value)}/></label>
        <select aria-label="播放速度" value={speed} onChange={e=>F(+e.target.value)}>
          {[1,3,6,12,24,48].map(n=><option key={n} value={n}>{n} 步 / 秒</option>)}
        </select>
      </div>
      <div className="row options">
        <label><input type="checkbox" checked={diff} onChange={e=>D(e.target.checked)}/> 標記差異</label>
        <label>比較基準步 <input type="number" aria-label="比較基準步" min="0" max={end} value={anchor}
          onChange={e=>A(Math.max(0,+e.target.value||0))}/></label>
        <button onClick={()=>A(here)}>以目前這步為基準</button>
        <label><input type="checkbox" checked={initial} onChange={e=>I(e.target.checked)}/> 並列初始狀態</label>
      </div>
      <p className="note">「暫停觀看」只停你的畫面，研究照常進行。觀測站沒有任何能暫停或改動研究的按鈕。</p>
    </section>

    <Cases open={open}/>
    <Runs open={open}/>
    <section className="runs"><div className="row spread"><h2>背景探索</h2><code>最新 30 筆 · 每 5 秒更新</code></div>
      {jobs.error?<p role="alert">{jobs.error}。{jobs.at?`以下是 ${clock(jobs.at)} 取得的清單。`:"狀態未知。"}</p>:null}
      {!jobs.data?(jobs.error?null:<p>讀取中…</p>):!jobs.data.length?<p>尚無紀錄。僅觀察模式不會產生新任務。</p>:
       <div className="scroll">{jobs.data.map(job=><button disabled={job.state!=="done"} key={job.id}
        aria-pressed={pilot==="job-"+job.id} onClick={()=>{open({type:"classic",id:"job-"+job.id},false);window.scrollTo(0,0)}}>
        <small>#{job.id}　·　{job.tier?("保存 "+job.tier):"已算到第 "+job.tick+" 步"}</small>
        <div>{job.rule}</div><code>SEED {job.seed}</code>
        <p>{job.report?(job.report.period?"週期 "+job.report.period:"未檢出週期"):job.state==="done"?"沒有報告":"尚未完成"}</p></button>)}</div>}
    </section>
  </>
}
