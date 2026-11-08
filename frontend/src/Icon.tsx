const PATHS={
 play:['M6 3 20 12 6 21Z'],
 pause:['M6 4h4v16H6z','M14 4h4v16h-4z'],
 restart:['M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8','M3 3v5h5'],
 replay:['M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8','M21 3v5h-5'],
 outbound:['M7 7h10v10','M7 17 17 7'],
}
export const Icon=({name}:{name:keyof typeof PATHS})=><svg className="icon" viewBox="0 0 24 24" aria-hidden="true">{PATHS[name].map(d=><path key={d} d={d}/>)}</svg>
