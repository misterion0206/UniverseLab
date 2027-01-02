import {useState, type ReactNode} from "react"
import {GiB, clock, fileUrl, num, usePoll} from "./api"

type Block={source:string,heading:string,text:string}
const STATUS:Record<string,string>={done:"已完成",active:"進行中",blocked:"受阻",planned:"未開始"}
const VERDICT:Record<string,string>={supported:"支持",contradicted:"相反",undecided:"未定",
  not_computed:"不計算（資料不全）",depends_on_time_step:"取決於步長"}

const Link=({name,children}:{name:string,children?:ReactNode})=><a href={fileUrl(name)}>{children??name}</a>

/** Enough Markdown for the project's own documents: paragraphs, lists and tables. */
export function Doc({block}:{block:Block}){
  return <div className="doc">
    {block.text.split(/\n\s*\n/).map((part,i)=>{
      const lines=part.split("\n")
      if(lines[0].startsWith("|")){
        const rows=lines.filter(l=>!/^\|[-:| ]+\|$/.test(l)).map(l=>l.slice(1,-1).split("|"))
        return <div className="scroll" key={i}><table><tbody>{rows.map((r,j)=><tr key={j}>
          {r.map((c,k)=>j?<td key={k}>{c}</td>:<th key={k}>{c}</th>)}</tr>)}</tbody></table></div>
      }
      if(/^(- |\d+\. )/.test(lines[0]))return <ul key={i}>{lines.map((l,j)=><li key={j}>{l.replace(/^(- |\d+\. )/,"")}</li>)}</ul>
      return <p key={i}>{part}</p>
    })}
    <small className="source">來源 <Link name={block.source}/>　「{block.heading}」</small>
  </div>
}
const Blocks=({items}:{items:Block[]})=><>{items.length?items.map((b,i)=><Doc key={i} block={b}/>):
  <p className="note">沒有記錄。</p>}</>

function Compare({list,ledgers}:{list:any[],ledgers:any[]}){
  return <div className="scroll"><table data-testid="compare"><thead><tr>
    <th>實驗</th><th>世界與版本</th><th>案例</th><th>檢出重複</th><th>CPU 秒</th><th>凍結判定</th></tr></thead>
    <tbody>{list.map(e=>{
      const local=ledgers.find(l=>l.id===e.id)?.ledger
      return <tr key={e.id}>
        <td>{e.id}<br/><span className="muted">{e.status==="published"?"已公布":"尚未公布"}</span></td>
        <td>{e.family??"未知"}<br/><span className="muted">引擎 {e.engine??"未知"}</span></td>
        <td>{e.counts?<>{num(e.counts.done)} / {num(e.counts.cases)}　缺失 {e.counts.missing}<br/><Link name={e.counts.source}/></>:
          local?.readable?<>帳本已觀測 {local.observed}<br/><a href={"/api/history/ledger?name="+e.id}>帳本摘要</a></>:"尚無公開表"}</td>
        <td>{e.counts?.levels.length?e.counts.levels.map((l:any)=><div className="bar" key={l.level}>
          <span>{l.level}　{l.detected}/{l.done}</span><i style={{width:(l.done?100*l.detected/l.done:0)+"%"}}/></div>):
          e.counts?"不以精確重複為指標":"尚無"}</td>
        <td>{e.counts?.cpu_s??"尚無"}</td>
        <td>{e.verdicts?<>{e.verdicts.items.map((v:any)=><div key={v.name}>{v.name}：{VERDICT[v.verdict]??v.verdict}</div>)}
          <Link name={e.verdicts.source}/></>:"沒有判定檔"}</td>
      </tr>})}</tbody></table></div>
}

export function Research(){
  const research=usePoll<any>("/api/history/research",30000)
  const ledgers=usePoll<any[]>("/api/history/experiments",10000)
  const [name,N]=useState("")
  const data=research.data
  if(!data)return <p role={research.error?"alert":"status"}>{research.error?`研究資料取不到：${research.error}`:"讀取研究資料中…"}</p>
  const chosen=data.experiments.find((e:any)=>e.id===name)??
    [...data.experiments].reverse().find((e:any)=>e.status==="published")??data.experiments[data.experiments.length-1]
  const work=data.work
  const tasks=(rows:any[])=>rows.length?<ul>{rows.map(t=><li key={t.id}><b className="id">{t.id}</b> {t.title}
    <br/><span className="muted">下一步：{t.next||"見交接紀錄"}</span></li>)}</ul>:<p className="note">沒有記錄。</p>
  return <div className="research">
    {research.error&&<p role="alert">{research.error}。以下是 {clock(research.at!)} 取得的內容。</p>}
    <section className="panel details"><h2>研究員現在做什麼</h2>
      <p>任務 {work.done} / {work.total} 項已驗收。項目大小不同，這不是研究完成率。（<Link name={work.source}/>）</p>
      <h3>進行中</h3>{tasks(work.active)}
      <h3>受阻</h3>{tasks(work.blocked)}
      <details><summary>依相依關係可以開始的項目（{work.ready.length}）</summary>{tasks(work.ready)}</details>
      <h3>最新交接的下一步</h3>{work.handoff?<Doc block={work.handoff}/>:<p className="note">沒有記錄。</p>}
    </section>

    <section className="panel details"><h2>實驗與執行版本比較</h2>
      <Compare list={data.experiments} ledgers={ledgers.data??[]}/>
      <p className="note">案例、檢出與 CPU 秒由公開表逐列計數。各實驗的母體與條件不同，比例不能直接互比。</p>
    </section>

    {chosen&&<section className="panel details" aria-label="單一實驗">
      <div className="row spread"><h2>{chosen.title??chosen.id}</h2>
        <select aria-label="選擇實驗" value={chosen.id} onChange={e=>N(e.target.value)}>
          {data.experiments.map((e:any)=><option key={e.id}>{e.id}</option>)}</select></div>
      {chosen.status!=="published"&&<p className="state">尚未公布結果。缺少的內容是未知，不是否定。</p>}
      <h3>研究假說與問題</h3><Blocks items={chosen.hypothesis}/>
      <h2 className="gap">五問卡</h2>
      {chosen.questions.map((q:any)=><div key={q.question}><h3>{q.question}</h3><Blocks items={q.answers}/></div>)}
      <h2 className="gap">已知、未知、反例</h2>
      <h3>已知現象（凍結判準下的結果）</h3><Blocks items={chosen.known}/>
      <h3>限制與未知</h3><Blocks items={chosen.unknown}/>
      <h3>反例與預測不符</h3><Blocks items={chosen.counterexample}/>
      <h3>原始資料</h3><ul className="files">{chosen.files.map((f:string)=><li key={f}><Link name={f}/></li>)}</ul>
    </section>}

    <section className="panel details"><h2>候選發現與候選研究</h2>
      <p className="note">下列是尚未凍結、尚未執行的草案，不是發現。</p>
      <Blocks items={data.candidates}/></section>

    {data.example.length>0&&<section className="panel details"><h2>白話示範：第 16 與第 46 步</h2>
      <dl className="card5">{data.example.map((q:any)=><div key={q.question}><dt>{q.question}</dt><dd>{q.text}</dd></div>)}</dl>
      <small className="source">來源 <Link name={data.example[0].source}/></small></section>}
  </div>
}

export function Machine(){
  const res=usePoll<any>("/api/history/resources",5000)
  const r=res.data
  if(!r)return <p role={res.error?"alert":"status"}>{res.error?`取不到電腦狀態：${res.error}`:"量測中…"}</p>
  const batches=r.processes.filter((p:any)=>!p.observer)
  return <div className="research">
    {res.error?<p role="alert">{res.error}。現在狀態未知，以下是 {clock(res.at!)} 的量測。</p>:
      <p className="note">本機即時量測（psutil），取得時間 {clock(res.at!)}。</p>}
    <section className="panel details"><h2>電腦</h2><dl>
      <dt>CPU 使用率</dt><dd>{r.cpu_percent.toFixed(0)}%</dd>
      <dt>可用記憶體</dt><dd>{GiB(r.memory_free)} / {GiB(r.memory_total)}</dd>
      <dt>可用磁碟</dt><dd>{GiB(r.disk_free)} / {GiB(r.disk_total)}</dd>
      <dt>批次此刻會讓步嗎</dt><dd>{r.yields_to?({CPU:"會，CPU 忙碌",memory:"會，記憶體不足",disk:"會，磁碟不足"} as any)[r.yields_to]:"不會"}</dd>
    </dl></section>
    <section className="panel details"><h2>正在執行的工作</h2>
      {batches.length?<ul>{batches.map((p:any)=><li key={p.pid}>{p.module} {p.phase??""}　程序 {p.pid}，
        累計 {p.cpu_s} CPU 秒，記憶體 {(p.rss/1024**2).toFixed(0)} MiB</li>)}</ul>:
        <p>沒有偵測到研究程序在執行。</p>}
      <h3>研究暫停狀態</h3>
      <p>{r.paused.length?`${r.paused.join("、")} 的批次資料夾有 pause 檔，研究被要求暫停。`:"沒有偵測到批次的 pause 檔。"}
        {r.stop_requested&&"背景工作程序被要求停止。"}</p>
      <p className="note">研究暫停由批次資料夾的 pause 檔控制。觀測站只顯示，不能下指令。畫面的「暫停觀看」與它無關。</p>
      <h3>本機帳本</h3>
      {r.ledgers.length?<ul>{r.ledgers.map((l:any)=><li key={l.id}>
        <a href={"/api/history/ledger?name="+l.id}>{l.id}</a>　{l.readable?
          <>已觀測 {l.observed}、已查證 {l.verified}，{(l.size/1024**2).toFixed(0)} MiB，最後寫入 {clock(l.written*1000)}</>:
          "暫時讀不到，進度未知"}</li>)}</ul>:<p className="note">這個資料夾沒有實驗帳本。</p>}
    </section>
  </div>
}
