import {useEffect, useRef, useState} from "react"
import {GiB, Refused, clock, fileUrl, get, num, why} from "./api"
import {View, unpack} from "./view"

export type Source = {type:"classic", id:string} | {type:"history", source:string, key:string, variant:number}
export const sourceId=(s:Source)=>s.type==="classic"?s.id:`${s.source}:${s.key}:${s.variant}`

type Meta = {
  kind:string, shape:number[], edges:number[][], rule:string, seed:number, end:number,
  state?:string, grade?:string, error?:string|null, replayable?:boolean, world?:string,
  layer?:string, hidden?:string|null, spec?:any, variants?:string[], published?:Record<string,string>|null,
  table?:string|null, panel?:string, ledger?:boolean, updated?:number|null, attempt?:number, edge_count?:number,
  saved?:{tier:string,reason:string}|null,
  stats?:{period:number|null}, card?:string, frames?:Uint8Array[], size?:number
}
export type Report = {end:number, ready:boolean, advancing:boolean}
const SPAN=32
const STATES:Record<string,string>={
  published:"已公布的研究案例（重演）", recorded:"本機帳本已觀測，尚未公布", missing:"公開表列為缺失，不是陰性結果",
  complete:"已完成到計畫終點", leased:"有寫入程序持有租約", waiting:"未完成，目前沒有程序在推進",
  retrying:"失敗後等待重試", stopped:"已停止", unreadable:"無法讀取", classic:"展示樣本（第一版引擎重演）"}

function useMeta(source:Source){
  const [meta,M]=useState<Meta|null>(null),[error,E]=useState<string|null>(null)
  const [advanced,A]=useState(0),[now,N]=useState(Date.now()),[attempt,again]=useState(0)
  const live=source.type==="history"&&source.source==="runs"
  useEffect(()=>{
    const c=new AbortController()
    let timer:number, last=-1
    if(!attempt){M(null);E(null);A(0)}
    const load=()=>{
      const url=source.type==="classic"?"/api/worlds/"+source.id:
        `/api/history/world?source=${source.source}&key=${encodeURIComponent(source.key)}&variant=${source.variant}`
      get(url,c.signal).then(data=>{
        if(source.type==="classic")
          M({...data,state:"classic",end:data.size-1,hidden:null,
             frames:unpack(data.frames,data.shape,data.size,data.kind==="field")})
        else{
          const end=data.source==="runs"?data.tick:data.end
          if(last>=0&&end>last)A(Date.now())
          last=end
          M({...data,end,error:data.error??null})
        }
        E(null)
        if(live){N(Date.now());timer=window.setTimeout(load,2000)}
      }).catch(e=>{
        if(c.signal.aborted)return
        E(why(e));N(Date.now())
        // A refusal is an answer. Only a lost connection or a busy ledger is worth asking again.
        if(live)timer=window.setTimeout(load,2000)
        else if(!(e instanceof Refused)||e.status>=500)timer=window.setTimeout(()=>again(n=>n+1),3000)
      })
    }
    load()
    return ()=>{c.abort();clearTimeout(timer)}
  },[sourceId(source),attempt])
  // Live only when the committed step grew recently and the last request succeeded.
  return {meta,error,advancing:live&&!error&&advanced>0&&now-advanced<15000}
}

/** Frames by window of 32. A frame that has not arrived is undefined, never a neighbour's. */
function useFrames(source:Source, meta:Meta|null, ticks:number[], layer:string){
  const cache=useRef(new Map<string,{frames:Uint8Array[],sha:string[]}>())
  const [,bump]=useState(0),[error,E]=useState<string|null>(null),[attempt,again]=useState(0)
  const wanted=source.type==="history"&&meta?.replayable
    ?[...new Set(ticks.map(t=>Math.floor(Math.min(t,meta.end)/SPAN)*SPAN))]:[]
  const name=(start:number)=>`${sourceId(source)}/${layer}/${start}`
  useEffect(()=>{
    const c=new AbortController()
    let timer:number
    E(null)
    for(const start of wanted){
      if(source.type!=="history"||!meta)break
      const stop=Math.min(start+SPAN,meta.end+1)
      if((cache.current.get(name(start))?.frames.length??0)>=stop-start)continue
      get(`/api/history/frames?source=${source.source}&key=${encodeURIComponent(source.key)}`
        +`&variant=${source.variant}&layer=${layer}&start=${start}&stop=${stop}`,c.signal).then(data=>{
        cache.current.set(name(start),
          {frames:unpack(data.frames,meta.shape,data.size,meta.kind==="field"),sha:data.sha256})
        if(cache.current.size>12)cache.current.delete(cache.current.keys().next().value!)
        bump(n=>n+1)
      }).catch(e=>{
        if(c.signal.aborted)return
        E(why(e))
        if(!(e instanceof Refused)||e.status>=500)timer=window.setTimeout(()=>again(n=>n+1),3000)
      })
    }
    return ()=>{c.abort();clearTimeout(timer)}
  },[sourceId(source),meta?.end,layer,attempt,wanted.join()])
  return {error, at(t:number){
    if(!meta)return undefined
    const tick=Math.min(t,meta.end)
    if(source.type==="classic")return {frame:meta.frames![tick],sha:undefined}
    const part=cache.current.get(name(Math.floor(tick/SPAN)*SPAN))
    const frame=part?.frames[tick%SPAN]
    return frame?{frame,sha:part!.sha[tick%SPAN]}:undefined
  }}
}

function Series({points,label}:{points:number[][],label:string}){
  const top=Math.max(...points.map(p=>p[1]))||1, end=points[points.length-1][0]||1
  const line=points.map(([x,y])=>`${(x/end*600).toFixed(1)},${(110-y/top*100).toFixed(1)}`).join(" ")
  return <figure>
    <svg viewBox="0 0 600 120" role="img" aria-label={`${label}隨步數的變化，最大 ${top}`}>
      <polyline points={line} fill="none" stroke="var(--mint)" strokeWidth="2"/></svg>
    <figcaption>{label}（現在重算）　第 0 至 {end} 步，縱軸最大 {Number(top.toPrecision(4))}</figcaption>
  </figure>
}

const NAMES:Record<string,string>={initial_on:"初始開啟數",final_on:"終點開啟數",first_repeat:"首次重複步",
  entry:"進入循環步",period:"週期",stream_sha256:"逐步摘要指紋"}

function Check({source,meta}:{source:Extract<Source,{type:"history"}>,meta:Meta}){
  const [report,R]=useState<any>(null),[state,S]=useState("")
  const show=(v:unknown)=>v===null||v===undefined||v===""?"無":
    typeof v==="number"&&!Number.isInteger(v)?v.toPrecision(6):String(v).length>20?String(v).slice(0,12)+"…":String(v)
  return <div className="check">
    <button disabled={state==="重算中…"} onClick={()=>{S("重算中…")
      get(`/api/history/check?source=${source.source}&key=${encodeURIComponent(source.key)}&variant=${source.variant}`)
        .then(r=>{R(r);S("")}).catch(e=>S(why(e)))}}>現在重算，並列原紀錄</button>
    {state&&<p role="status">{state}</p>}
    {report&&<>
      <div className="scroll"><table data-testid="check"><thead><tr><th>項目</th>
        <th>公開表原值{report.table&&<> （<a href={fileUrl(report.table)}>{report.table}</a>）</>}</th>
        <th>本機帳本原紀錄{report.ledger&&<> （<a href={"/api/history/ledger?name="+source.source}>帳本摘要</a>）</>}</th>
        <th>現在重算</th><th>比對</th></tr></thead>
        <tbody>{report.rows.map((r:any)=><tr key={r.name}>
          <td>{NAMES[r.name]??r.name}</td><td title={r.table??""}>{show(r.table)}</td>
          <td title={r.ledger??""}>{show(r.ledger)}</td><td title={r.now??""}>{show(r.now)}</td>
          <td>{r.difference!==undefined?"差 "+r.difference.toExponential(1):
            r.same===null?"無原值可比":r.same?"一致":"不一致"}</td></tr>)}</tbody></table></div>
      <p className="note">重算使用目前這套引擎，不是獨立實作。{meta.grade!=="bitwise"&&"連續場只在容差內重現，不比對指紋，也不判斷循環。"}</p>
      <Series points={report.series} label={report.measure}/>
    </>}
  </div>
}

export function Pane({id,source,tick,anchor,diff,initial,onReport,onRemove,onVariant}:{
  id:string, source:Source, tick:number, anchor:number, diff:boolean, initial:boolean,
  onReport:(id:string,report:Report)=>void, onRemove?:()=>void, onVariant:(v:number)=>void}){
  const {meta,error,advancing}=useMeta(source)
  const [layer,L]=useState("visible")
  const here=meta?Math.min(tick,meta.end):0, base=meta?Math.min(anchor,meta.end):0
  const frames=useFrames(source,meta,[here,base,...(initial?[0]:[])],layer)
  const now=frames.at(here), ref=frames.at(base), first=frames.at(0)
  useEffect(()=>{if(meta)onReport(id,{end:meta.end??0,ready:!!now,advancing})},[meta?.end,!!now,advancing])
  const title=source.type==="classic"?source.id:`${source.source==="runs"?"":source.source+" "}${source.key}`
  const drop=onRemove&&<button onClick={onRemove} aria-label={`移除 ${title}`}>移除</button>
  if(!meta||meta.replayable===false)return <article className="panel pane">
    <div className="row spread title"><h2>{title}</h2>{drop}</div>
    <p className="body" role={error||meta?"alert":"status"}>{error?`讀取失敗：${error}`:
      meta?`無法重演這筆紀錄：${meta.error}`:"讀取中…"}</p></article>
  const field=meta.kind==="field"
  const changed=now&&ref?now.frame.reduce((sum,n,i)=>sum+Number(n!==ref.frame[i]),0):null
  const average=now?now.frame.reduce((s,v)=>s+v,0)/now.frame.length/(field?255:1):null
  const problem=error||frames.error
  const text=meta.spec?.initialization
  return <article className="panel pane">
    <div className="row spread title"><h2>{meta.rule}</h2>
      <code>SEED {meta.seed}　/　{meta.shape.join(" × ")}</code>{drop}</div>
    <div className="split">
      <div>
        {tick>meta.end&&<p className="note" role="status">這個世界只觀測到第 {meta.end} 步，畫面停在那一步。</p>}
        <div className={initial?"pair":""}>
          {initial&&<div><small>初始狀態（第 0 步）</small>
            <View world={meta} frame={first?.frame} label={title+" 初始狀態"}/></div>}
          <div>{initial&&<small>目前狀態（第 {here} 步）</small>}
            <View world={meta} frame={now?.frame} base={diff?ref?.frame:undefined} label={title}/></div>
        </div>
        {!now&&<p className="note" role="status">{problem?`這一段無法取得：${problem}`:`第 ${here} 步載入中…`}</p>}
        {!field&&average===0&&<p className="note">第 {here} 步沒有任何開啟的{meta.kind==="graph"?"節點":"格子"}，所以畫面是空的。</p>}
        {problem&&now&&<p className="note" role="alert">最新狀態未知：{problem}。畫面是先前取得的資料。</p>}
      </div>
      <div className="details">
        <p className="state" data-testid="state">{advancing?"即時：這個世界正在前進":STATES[meta.state!]??meta.state}</p>
        {source.type==="history"&&source.source==="runs"&&!advancing&&meta.updated&&
          <p className="note">帳本最後寫入 {clock(meta.updated*1000)}。最新已提交第 {meta.end} 步。</p>}
        {meta.error&&<p className="note">紀錄的錯誤：{meta.error}</p>}
        {(meta.variants?.length??0)>1&&source.type==="history"&&<select aria-label="時間步長" value={source.variant}
          onChange={e=>onVariant(+e.target.value)}>{meta.variants!.map((v,i)=><option key={v} value={i}>{v}</option>)}</select>}
        {meta.hidden&&<select aria-label="顯示層" value={layer} onChange={e=>L(e.target.value)}>
          <option value="visible">{meta.layer}</option><option value="hidden">{meta.hidden}</option></select>}
        <h3>{field?"畫面與第 "+base+" 步不同的格數":"與第 "+base+" 步的差異"}</h3>
        <div className="value" data-testid="difference">{changed===null?"未取得":num(changed)}
          <span> / {num(meta.shape.reduce((x,y)=>x*y,1))}</span></div>
        {field&&<p className="note">這是 8 位元顯示值的比較，不能用來判斷重複。連續場只在容差內重現。</p>}
        {!field&&meta.hidden&&now?.sha&&ref?.sha&&<p className="note" data-testid="whole">
          含隱藏層的完整狀態：{now.sha===ref.sha?"相同":"不同"}</p>}
        <dl>
          <dt>{field?"畫面平均亮度":"開啟比例"}</dt><dd>{average===null?"未取得":(average*100).toFixed(2)+"%"}</dd>
          <dt>演化法則</dt><dd>{meta.rule}</dd>
          <dt>亂數種子</dt><dd>{meta.seed}</dd>
          <dt>已觀測到</dt><dd>第 {meta.end} 步</dd>
          {meta.grade&&<><dt>重現等級</dt><dd>{meta.grade==="bitwise"?"逐位元":"容差內"}</dd></>}
          {meta.stats&&<><dt>完整軌跡週期</dt><dd>{meta.stats.period??"未檢出"}</dd></>}
          {meta.edge_count?<><dt>連線數</dt><dd>{num(meta.edge_count)}</dd></>:null}
          {meta.saved&&<><dt>保存層級</dt><dd>{meta.saved.tier}</dd></>}
        </dl>
        <p className="note" data-testid="origin">{source.type==="classic"?"數字由展示樣本的狀態現場計算。":<>
          差異與{field?"亮度":"比例"}由這一步的狀態現場計算。種子與參數來自{meta.panel
            ?<a href={fileUrl(meta.panel)}>{meta.panel}</a>
            :<a href={`/api/history/world?source=runs&key=${encodeURIComponent(source.key)}`}>這筆紀錄的原始內容</a>}
          {now?.sha&&<>，狀態 SHA-256 為 <code title={now.sha}>{now.sha.slice(0,12)}…</code></>}。</>}</p>
        {meta.spec&&<details><summary>完整參數與初始狀態產生方式</summary>
          {text&&<p>由種子以 {text.generator} 產生。</p>}
          <pre>{JSON.stringify(meta.spec,null,1)}</pre></details>}
        {meta.card&&<><h3>研究筆記</h3><p>{meta.card}</p><code>規則分析 · 離線</code></>}
        {source.type==="classic"&&source.id.startsWith("job-")&&<JobReport id={+source.id.slice(4)} period={meta.stats?.period??null}/>}
      </div>
    </div>
    {source.type==="history"&&source.source!=="runs"&&<div className="evidence">
      {meta.published&&meta.table&&<details><summary>公開表原始列</summary>
        <p><a href={fileUrl(meta.table)}>{meta.table}</a>　列鍵 {source.key}</p>
        <dl>{Object.entries(meta.published).map(([k,v])=><div className="kv" key={k}><dt>{k}</dt><dd>{v===""?"無":v}</dd></div>)}</dl>
      </details>}
      <Check key={sourceId(source)} source={source} meta={meta}/>
    </div>}
  </article>
}

function JobReport({id,period}:{id:number,period:number|null}){
  const [old,O]=useState<{period:number|null}|null|undefined>(undefined)
  useEffect(()=>{get("/api/jobs").then(jobs=>O(jobs.find((j:any)=>j.id===id)?.report??null))
    .catch(()=>O(null))},[id])
  const show=(p:number|null)=>p??"未檢出"
  return <><h3>原版與後算報告</h3><dl data-testid="reports">
    <dt>原版保存的週期</dt><dd>{old===undefined?"讀取中":old?show(old.period):"取不到原版"}</dd>
    <dt>現在重算的週期</dt><dd>{show(period)}</dd></dl></>
}
