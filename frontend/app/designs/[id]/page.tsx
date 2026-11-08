import Link from 'next/link'
import {notFound} from 'next/navigation'
import {App} from '../../../src/App'
import {designs} from '../../../src/designs/catalog'

export function generateStaticParams() { return designs.map(({id})=>({id})) }

export default async function DesignPage({params}:{params:Promise<{id:string}>}) {
  const {id}=await params
  const index=designs.findIndex(design=>design.id===id)
  if(index<0) notFound()
  const design=designs[index]
  return <>
    <nav className="design-toolbar" aria-label="Design alternatives">
      <Link href="/designs">← All designs</Link>
      <span>{design.id} / {designs.length} <strong>{design.name}</strong></span>
      <div><Link href={`/designs/${designs[(index+9)%10].id}`}>← Previous</Link><Link href={`/designs/${designs[(index+1)%10].id}`}>Next →</Link><Link href="/">Original</Link></div>
    </nav>
    <div className={`design-${id}`}><App/></div>
  </>
}
