import type {Metadata,Viewport} from 'next'
import {Barlow_Condensed,Inter} from 'next/font/google'
import type {ReactNode} from 'react'
import '../src/style.css'
const inter=Inter({subsets:['latin'],style:['normal','italic'],variable:'--font-inter'})
const barlow=Barlow_Condensed({subsets:['latin'],weight:'700',variable:'--font-barlow'})
export const metadata:Metadata={title:'Pitwall · Local F1 timing'}
export const viewport:Viewport={width:'device-width',initialScale:1,themeColor:'#101318'}
export default function RootLayout({children}:{children:ReactNode}){return <html lang="en" className={`${inter.variable} ${barlow.variable}`} suppressHydrationWarning><body>{children}</body></html>}
