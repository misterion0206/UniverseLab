import {useState} from "react"
import {createRoot} from "react-dom/client"
import {clock, usePoll} from "./api"
import {Observe} from "./observe"
import {Machine, Research} from "./research"
import "./style.css"

const TABS=[["observe","觀看宇宙"],["research","研究脈絡"],["machine","電腦與工作"]]

function App(){
  const [tab,S]=useState("observe")
  const health=usePoll<unknown>("/api/catalog",3000)
  return <main>
    <header className="row spread">
      <div className="row"><i className="mark"/><strong>UniverseLab</strong><span className="muted">宇宙觀測站</span></div>
      <small>●　唯讀觀察　 /　 v0.2</small>
    </header>
    {health.error&&<p className="offline" role="alert">連線中斷。{health.at?`畫面是 ${clock(health.at)} 前取得的資料，`:""}目前狀態未知，沒有即時更新。</p>}
    <nav className="row tabs" aria-label="頁面">
      {TABS.map(([k,t])=><button key={k} aria-current={tab===k?"page":undefined} aria-pressed={tab===k}
        onClick={()=>S(k)}>{t}</button>)}
    </nav>
    {/* The observation view stays mounted, so switching pages does not lose the place. */}
    <div hidden={tab!=="observe"}><Observe/></div>
    {tab==="research"&&<Research/>}
    {tab==="machine"&&<Machine/>}
  </main>
}
createRoot(document.getElementById("root")!).render(<App/>)
