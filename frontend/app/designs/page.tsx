import Link from 'next/link'
import type {CSSProperties} from 'react'
import {designs} from '../../src/designs/catalog'

function Preview({id}:{id:string}) {
  return <div className="design-preview" aria-hidden="true"><div className={`design-${id}`}><main>
    <header><span className="brand">P<span>Ⅱ</span>TWALL</span><span className="badge">DEMO PREVIEW</span></header>
    <section className="hero"><div className="eyebrow">ILLUSTRATIVE SESSION</div><h1>Singapore Grand Prix</h1><div className="session-meta">Marina Bay <span>/</span> Race <span>/</span> LAP 24 / 62</div></section>
    <div className="conditions"><span>Track clear</span><span>AIR <b>29°</b></span><span>TRACK <b>34°</b></span></div>
    <div className="layout"><div className="main-column">
      <section className="panel track-map"><div className="panel-heading"><h2>Circuit overview</h2><span>SECTOR 2</span></div><svg viewBox="0 0 600 230"><path d="M90 160 L55 95 L120 55 L230 55 L250 90 L355 90 L390 50 L510 50 L535 100 L475 145 L400 145 L360 180 L240 180 L220 145 L145 145 Z" fill="none" stroke="currentColor" strokeWidth="10" strokeLinejoin="round" opacity=".5"/><circle cx="250" cy="90" r="10" fill="#ff7b45"/><circle cx="400" cy="145" r="10" fill="#42c9d5"/></svg></section>
      <section className="panel timing"><div className="panel-heading"><h2>Timing tower</h2><span>ILLUSTRATIVE DATA</span></div><table><thead><tr><th>POS</th><th>DRIVER</th><th>GAP</th><th>LAST LAP</th></tr></thead><tbody>{['NOR','LEC','VER'].map((driver,i)=><tr key={driver}><td className="position">{i+1}</td><td><div className="driver">{driver}<small>{['McLaren','Ferrari','Red Bull'][i]}</small></div></td><td>{i?`+${i*2}.340`:'LEADER'}</td><td>1:36.842</td></tr>)}</tbody></table></section>
    </div><aside><section className="panel predictions"><div className="panel-heading"><h2>Pre-race pace</h2><span>FIXED</span></div><p className="description">Relative pace ranking</p>{['NOR','VER','LEC'].map((driver,i)=><div className="prediction-row" key={driver}><b>{i+1}</b><span>{driver}<small>All features available</small></span><code>1.00{i}4</code></div>)}</section><section className="panel race-control"><div className="panel-heading"><h2>Race control</h2></div><article><time>13:24:08</time><p>TRACK CLEAR</p></article></section></aside></div>
  </main></div></div>
}

export default function DesignsPage() {
  return <main className="design-gallery">
    <nav className="gallery-nav"><Link href="/">PⅡTWALL / DESIGN STUDIO</Link><Link href="/">Open original dashboard ↗</Link></nav>
    <div className="gallery-intro"><p>TEN PERSPECTIVES. ONE PITWALL.</p><h1>Find your race view.</h1><div>Ten alternative interfaces for the same timing dashboard. Open a design to use it with your current session.</div><small>Gallery thumbnails use illustrative data. Each full dashboard connects to your local backend.</small></div>
    <div className="design-grid">{designs.map(design=><Link className="design-card" href={`/designs/${design.id}`} key={design.id} style={{'--design-accent':design.color} as CSSProperties}>
      <Preview id={design.id}/><div className="design-card-copy"><span>{design.id}</span><div><h2>{design.name}</h2><p>{design.description}</p></div><b aria-hidden="true">↗</b></div>
    </Link>)}</div>
  </main>
}
