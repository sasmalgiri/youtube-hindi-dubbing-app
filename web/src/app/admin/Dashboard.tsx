'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { addProviderTopup, getAdminDashboard, revealCustomer, type AdminDashboard, type DashCustomer } from '@/lib/api';

const PROVIDER_COLORS: Record<string, string> = {
    groq: '#f59e0b', openai: '#14b8a6', sarvam: '#a78bfa', gemini: '#60a5fa', elevenlabs: '#f472b6', cerebras: '#94a3b8',
};
const SERIES = ['#60a5fa', '#f59e0b', '#a78bfa', '#14b8a6', '#f472b6', '#94a3b8'];
const LIVE_MS = 15000;

const inr = (n: number | null | undefined) => (n == null ? '—' : `₹${n.toLocaleString('en-IN', { maximumFractionDigits: Math.abs(n) < 100 ? 2 : 0 })}`);
const hrs = (n: number | null | undefined) => (n == null ? '—' : `${n.toLocaleString('en-IN', { maximumFractionDigits: 2 })} h`);
const date = (ts: number) => new Date(ts * 1000).toLocaleDateString('en-IN', { day: 'numeric', month: 'short' });

const STYLES = `
@keyframes vd-fade-up { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@keyframes vd-grow { from { transform: scaleY(0); } to { transform: scaleY(1); } }
@keyframes vd-grow-x { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes vd-draw { from { stroke-dashoffset: var(--len); } to { stroke-dashoffset: 0; } }
@keyframes vd-pulse { 0% { box-shadow: 0 0 0 0 rgba(34,197,94,.6); } 70% { box-shadow: 0 0 0 8px rgba(34,197,94,0); } 100% { box-shadow: 0 0 0 0 rgba(34,197,94,0); } }
@keyframes vd-shimmer { from { background-position: -400px 0; } to { background-position: 400px 0; } }
.vd-in { animation: vd-fade-up .45s ease-out both; }
.vd-bar { transform-box: fill-box; transform-origin: bottom; animation: vd-grow .6s cubic-bezier(.2,.8,.2,1) both; }
.vd-hbar { transform-origin: left; animation: vd-grow-x .7s cubic-bezier(.2,.8,.2,1) both; transition: width .5s ease; }
.vd-line { stroke-dasharray: var(--len); animation: vd-draw 1s ease-out both; }
.vd-dot { width: 8px; height: 8px; border-radius: 9999px; background: #22c55e; animation: vd-pulse 2s infinite; }
.vd-skel { background: linear-gradient(90deg, rgba(255,255,255,.04) 0, rgba(255,255,255,.10) 40%, rgba(255,255,255,.04) 80%); background-size: 800px 100%; animation: vd-shimmer 1.4s infinite linear; border-radius: 12px; }
.vd-card { transition: transform .2s ease, border-color .2s ease, background-color .2s ease; }
.vd-card:hover { transform: translateY(-2px); border-color: rgba(255,255,255,.18); }
@media (prefers-reduced-motion: reduce) {
  .vd-in, .vd-bar, .vd-hbar, .vd-line, .vd-dot, .vd-skel { animation: none !important; }
  .vd-card, .vd-card:hover { transition: none; transform: none; }
}`;

function reducedMotion() {
    try { return window.matchMedia('(prefers-reduced-motion: reduce)').matches; } catch { return false; }
}

/** Animates a number from its previous value to the new one. */
function useCountUp(target: number | null | undefined, ms = 700) {
    const [v, setV] = useState<number | null>(target ?? null);
    const from = useRef<number>(0);
    useEffect(() => {
        if (target == null) { setV(null); return; }
        if (reducedMotion()) { setV(target); from.current = target; return; }
        const start = performance.now(), a = from.current, b = target;
        let raf = 0;
        const step = (t: number) => {
            const k = Math.min(1, (t - start) / ms), e = 1 - Math.pow(1 - k, 3);
            setV(a + (b - a) * e);
            if (k < 1) raf = requestAnimationFrame(step); else from.current = b;
        };
        raf = requestAnimationFrame(step);
        return () => cancelAnimationFrame(raf);
    }, [target, ms]);
    return v;
}

function Delta({ now, prev, goodUp = true }: { now: number; prev: number | null | undefined; goodUp?: boolean }) {
    if (prev == null) return null;
    if (prev === 0 && now === 0) return <span className="text-text-muted">no change</span>;
    if (prev === 0) return <span className="text-text-muted">new</span>;
    const pct = ((now - prev) / Math.abs(prev)) * 100;
    const up = pct >= 0, good = up === goodUp;
    return <span style={{ color: Math.abs(pct) < 0.5 ? undefined : good ? '#22c55e' : '#ef4444' }}>{up ? '▲' : '▼'} {Math.abs(pct).toFixed(0)}% vs previous</span>;
}

function Tile({ label, value, fmt, sub, delta, warn, i = 0 }: {
    label: string; value: number | null | undefined; fmt: (n: number | null | undefined) => string;
    sub?: React.ReactNode; delta?: React.ReactNode; warn?: boolean; i?: number;
}) {
    const v = useCountUp(value);
    return (
        <div className={`vd-card vd-in rounded-xl border p-3 ${warn ? 'border-error/50 bg-error/10' : 'border-border bg-card/40'}`} style={{ animationDelay: `${i * 40}ms` }}>
            <div className="text-[11px] uppercase tracking-wider text-text-muted">{label}</div>
            <div className="text-xl font-semibold text-text-primary mt-1 tabular-nums">{fmt(v)}</div>
            {delta && <div className="text-[11px] mt-0.5">{delta}</div>}
            {sub && <div className="text-[11px] text-text-muted mt-0.5">{sub}</div>}
        </div>
    );
}

function Panel({ title, note, children, i = 0 }: { title: string; note?: React.ReactNode; children: React.ReactNode; i?: number }) {
    return (
        <section className="vd-in rounded-xl border border-border bg-card/40 p-4 space-y-3" style={{ animationDelay: `${120 + i * 50}ms` }}>
            <div className="flex items-baseline justify-between gap-2 flex-wrap">
                <h2 className="text-xs uppercase tracking-wider text-text-muted">{title}</h2>
                {note && <span className="text-[11px] text-text-muted">{note}</span>}
            </div>
            {children}
        </section>
    );
}

function Empty() { return <p className="text-xs text-text-muted py-6 text-center">No data yet. It appears here as soon as there is activity.</p>; }

/** Two-series line chart with area and a hover readout. */
function LineChart({ rows, a, b, colors, fmt }: { rows: Record<string, number | string>[]; a: string; b: string; colors: [string, string]; fmt: (n: number) => string }) {
    const W = 720, H = 180, P = 8;
    const [hover, setHover] = useState<number | null>(null);
    const vals = rows.flatMap((r) => [Number(r[a]) || 0, Number(r[b]) || 0]);
    const max = Math.max(1e-9, ...vals);
    if (!rows.length || vals.every((x) => x === 0)) return <Empty />;
    const x = (i: number) => P + (i * (W - 2 * P)) / Math.max(1, rows.length - 1);
    const y = (v: number) => H - P - (v / max) * (H - 2 * P);
    const path = (k: string) => rows.map((r, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(Number(r[k]) || 0).toFixed(1)}`).join(' ');
    const area = (k: string) => `${path(k)} L${x(rows.length - 1)},${H - P} L${x(0)},${H - P} Z`;
    const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
        const rect = e.currentTarget.getBoundingClientRect();
        const i = Math.round(((e.clientX - rect.left) / rect.width * W - P) / ((W - 2 * P) / Math.max(1, rows.length - 1)));
        setHover(Math.max(0, Math.min(rows.length - 1, i)));
    };
    return (
        <div>
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-44" role="img" aria-label={`${a} and ${b} per day`} onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
                <defs>
                    {[a, b].map((k, i) => (
                        <linearGradient key={k} id={`vd-g-${k}`} x1="0" x2="0" y1="0" y2="1">
                            <stop offset="0%" stopColor={colors[i]} stopOpacity="0.35" /><stop offset="100%" stopColor={colors[i]} stopOpacity="0" />
                        </linearGradient>
                    ))}
                </defs>
                {[0.25, 0.5, 0.75].map((g) => <line key={g} x1={P} x2={W - P} y1={y(max * g)} y2={y(max * g)} stroke="rgba(255,255,255,.06)" />)}
                {[a, b].map((k, i) => (
                    <g key={k}>
                        <path d={area(k)} fill={`url(#vd-g-${k})`} className="vd-in" />
                        <path d={path(k)} fill="none" stroke={colors[i]} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round"
                              className="vd-line" style={{ ['--len' as string]: 2000 } as React.CSSProperties} />
                    </g>
                ))}
                {hover !== null && (
                    <g>
                        <line x1={x(hover)} x2={x(hover)} y1={P} y2={H - P} stroke="rgba(255,255,255,.25)" strokeDasharray="3 3" />
                        {[a, b].map((k, i) => <circle key={k} cx={x(hover)} cy={y(Number(rows[hover][k]) || 0)} r={4} fill={colors[i]} stroke="#0b0b10" strokeWidth={2} />)}
                    </g>
                )}
            </svg>
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-text-muted mt-1">
                <div className="flex gap-3">{[a, b].map((k, i) => <span key={k} className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-full" style={{ background: colors[i] }} />{k.replace('_', ' ')}</span>)}</div>
                <span className="tabular-nums">{hover !== null ? `${rows[hover].day}: ${a.replace('_', ' ')} ${fmt(Number(rows[hover][a]) || 0)} · ${b.replace('_', ' ')} ${fmt(Number(rows[hover][b]) || 0)}` : 'hover the chart for a day'}</span>
            </div>
        </div>
    );
}

/** Stacked daily bars that grow in. */
function StackedBars({ rows, keys, colors, unit }: { rows: Record<string, number | string>[]; keys: string[]; colors: Record<string, string>; unit: (n: number) => string }) {
    const W = 720, H = 150, pad = 2;
    const totals = rows.map((r) => keys.reduce((s, k) => s + (Number(r[k]) || 0), 0));
    const max = Math.max(1e-9, ...totals);
    const bw = W / Math.max(1, rows.length);
    const [hover, setHover] = useState<number | null>(null);
    if (!rows.length || totals.every((t) => t === 0)) return <Empty />;
    return (
        <div>
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-36" role="img" aria-label="Daily chart" onMouseLeave={() => setHover(null)}>
                {rows.map((r, i) => {
                    let yy = H;
                    return (
                        <g key={String(r.day)} onMouseEnter={() => setHover(i)}>
                            <rect x={i * bw} y={0} width={bw} height={H} fill="transparent" />
                            {keys.map((k) => {
                                const h = ((Number(r[k]) || 0) / max) * (H - 4);
                                yy -= h;
                                return h > 0 ? <rect key={k} className="vd-bar" style={{ animationDelay: `${i * 12}ms` }} x={i * bw + pad} y={yy} width={Math.max(1, bw - pad * 2)} height={h}
                                                     fill={colors[k] || '#94a3b8'} rx={2} opacity={hover === null || hover === i ? 1 : 0.4} /> : null;
                            })}
                        </g>
                    );
                })}
            </svg>
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-text-muted mt-1">
                <div className="flex flex-wrap gap-3">{keys.map((k) => <span key={k} className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm" style={{ background: colors[k] }} />{k}</span>)}</div>
                <span className="tabular-nums">{hover !== null ? `${rows[hover].day}: ${keys.map((k) => `${k} ${unit(Number(rows[hover][k]) || 0)}`).join(' · ')}` : 'hover a day'}</span>
            </div>
        </div>
    );
}

function Donut({ items, fmt }: { items: { name: string; value: number; color: string }[]; fmt: (n: number) => string }) {
    const total = items.reduce((s, i) => s + i.value, 0);
    const [hover, setHover] = useState<number | null>(null);
    if (!items.length || total <= 0) return <Empty />;
    const R = 52, C = 2 * Math.PI * R;
    let off = 0;
    return (
        <div className="flex items-center gap-4 flex-wrap">
            <svg viewBox="0 0 140 140" className="w-36 h-36 -rotate-90" role="img" aria-label="Share of provider spend">
                <circle cx="70" cy="70" r={R} fill="none" stroke="rgba(255,255,255,.06)" strokeWidth="18" />
                {items.map((it, i) => {
                    const len = (it.value / total) * C;
                    const el = <circle key={it.name} cx="70" cy="70" r={R} fill="none" stroke={it.color} strokeWidth={hover === i ? 22 : 18}
                                       strokeDasharray={`${len} ${C - len}`} strokeDashoffset={-off} className="vd-in"
                                       style={{ transition: 'stroke-width .2s', animationDelay: `${i * 80}ms` }}
                                       onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} />;
                    off += len;
                    return el;
                })}
            </svg>
            <ul className="text-xs space-y-1 min-w-[10rem]">
                {items.map((it, i) => (
                    <li key={it.name} className={`flex items-center gap-2 ${hover === i ? 'text-text-primary' : ''}`} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
                        <span className="w-2.5 h-2.5 rounded-full" style={{ background: it.color }} />
                        <span className="flex-1">{it.name}</span>
                        <span className="tabular-nums text-text-primary">{fmt(it.value)}</span>
                        <span className="tabular-nums text-text-muted w-10 text-right">{((it.value / total) * 100).toFixed(0)}%</span>
                    </li>
                ))}
            </ul>
        </div>
    );
}

function HBars({ items, unit }: { items: { name: string; value: number; color?: string }[]; unit: (n: number) => string }) {
    const max = Math.max(1e-9, ...items.map((i) => i.value));
    if (!items.length || items.every((i) => i.value === 0)) return <Empty />;
    return (
        <ul className="space-y-2">
            {items.map((i, k) => (
                <li key={i.name} className="text-xs">
                    <div className="flex justify-between gap-2"><span className="text-text-secondary truncate">{i.name}</span><span className="text-text-primary tabular-nums">{unit(i.value)}</span></div>
                    <div className="h-2 rounded-full bg-white/5 mt-1 overflow-hidden">
                        <div className="vd-hbar h-2 rounded-full" style={{ width: `${(i.value / max) * 100}%`, background: i.color || '#60a5fa', animationDelay: `${k * 60}ms` }} />
                    </div>
                </li>
            ))}
        </ul>
    );
}

function CustomerRow({ c, token }: { c: DashCustomer; token: string }) {
    const [email, setEmail] = useState<string | null>(null);
    const [err, setErr] = useState('');
    const show = async () => {
        const reason = window.prompt('Why do you need this customer\'s email? (support, refund, billing, fraud check). This is logged.');
        if (!reason) return;
        try { setEmail((await revealCustomer(token, c.id, reason)).email); setErr(''); }
        catch (e) { setErr(e instanceof Error ? e.message : 'Failed'); }
    };
    return (
        <tr className="border-t border-white/5 hover:bg-white/[.03] transition-colors">
            <td className="py-2 pr-2">{email || c.email} {!email && <button onClick={show} className="ml-1 text-[11px] underline text-text-muted hover:text-text-primary">Show</button>}{err && <span className="text-error ml-1">{err}</span>}</td>
            <td className="pr-2">{date(c.joined)}</td>
            <td className="pr-2 tabular-nums">{hrs(c.bought_sec / 3600)}</td>
            <td className="pr-2 tabular-nums">{hrs(c.used_sec / 3600)}</td>
            <td className="pr-2">{date(c.last_activity)}</td>
            <td>{c.paying && <span className="px-1.5 py-0.5 rounded-full text-[10px] bg-emerald-500/15 text-emerald-300">paying</span>}</td>
        </tr>
    );
}

function Skeleton() {
    return (
        <div className="space-y-4" aria-busy="true" aria-label="Loading dashboard">
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">{Array.from({ length: 8 }).map((_, i) => <div key={i} className="vd-skel h-20" />)}</div>
            <div className="vd-skel h-56" />
            <div className="grid md:grid-cols-2 gap-4"><div className="vd-skel h-48" /><div className="vd-skel h-48" /></div>
        </div>
    );
}

export default function Dashboard({ token }: { token: string }) {
    const [d, setD] = useState<AdminDashboard | null>(null);
    const [err, setErr] = useState('');
    const [days, setDays] = useState(30);
    const [showAll, setShowAll] = useState(false);
    const [updated, setUpdated] = useState<number>(0);
    const [, tick] = useState(0);

    const load = useCallback((auto: boolean) => {
        getAdminDashboard(token, days, auto).then((x) => { setD(x); setErr(''); setUpdated(Date.now()); })
            .catch((e) => setErr(String(e.message || e)));
    }, [token, days]);

    useEffect(() => { load(false); }, [load]);
    useEffect(() => {
        const live = setInterval(() => { if (document.visibilityState === 'visible') load(true); }, LIVE_MS);
        const clock = setInterval(() => tick((n) => n + 1), 1000);
        return () => { clearInterval(live); clearInterval(clock); };
    }, [load]);

    const topup = async () => {
        const provider = window.prompt('Which provider did you top up? (groq, openai, sarvam, gemini)')?.trim().toLowerCase();
        if (!provider) return;
        const amt = Number(window.prompt(`Amount added to ${provider}, in ₹ (convert USD at today's rate)`));
        if (!amt || amt <= 0) return;
        try { await addProviderTopup(token, provider, amt); load(true); } catch (e) { alert(e instanceof Error ? e.message : 'Failed'); }
    };

    const ago = updated ? Math.max(0, Math.round((Date.now() - updated) / 1000)) : null;
    const header = (
        <div className="flex items-center justify-between gap-3 flex-wrap">
            <div className="flex items-center gap-2 text-xs text-text-muted">
                <span className="vd-dot" aria-hidden />
                <span>Live · updates every {LIVE_MS / 1000}s{ago !== null && ` · updated ${ago}s ago`}</span>
            </div>
            <div className="inline-flex rounded-lg border border-white/10 overflow-hidden text-xs" role="group" aria-label="Period">
                {[7, 30, 90].map((n) => (
                    <button key={n} onClick={() => setDays(n)} className={`px-3 py-1.5 transition-colors ${days === n ? 'bg-white/10 text-text-primary' : 'hover:bg-white/5'}`}>{n} days</button>
                ))}
            </div>
        </div>
    );

    if (err && !d) return <><style>{STYLES}</style>{header}<p role="alert" className="text-error mt-3">{err}</p></>;
    if (!d) return <><style>{STYLES}</style>{header}<div className="mt-4"><Skeleton /></div></>;

    const pv = d.providers, m = d.margin, prev = d.prev;
    const providers = Array.from(new Set(pv.daily.flatMap((r) => Object.keys(r).filter((k) => k !== 'day'))));
    const provTotals = providers.map((p) => ({ name: p, value: pv.daily.reduce((s, r) => s + (Number(r[p]) || 0), 0), color: PROVIDER_COLORS[p] || '#94a3b8' }))
        .filter((x) => x.value > 0).sort((x, y) => y.value - x.value);
    const lowCredit = Object.values(pv.balances).some((b) => b.left_inr < 500);
    const per = `${d.days} days`;

    return (
        <div className="space-y-5" data-testid="dashboard">
            <style>{STYLES}</style>
            {header}
            {err && <p role="alert" className="text-xs text-error">Last refresh failed: {err}</p>}

            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <Tile i={0} label="Revenue today" value={d.revenue.today} fmt={inr} sub={`7 days ${inr(d.revenue['7d'])}`} />
                <Tile i={1} label={`Revenue, ${per}`} value={m.revenue_30d} fmt={inr} delta={<Delta now={m.revenue_30d} prev={prev?.revenue} />}
                      sub={`GST ${inr(d.revenue.gst_30d)} · refunds ${inr(d.revenue.refunds_30d)}`} />
                <Tile i={2} label={`Provider cost, ${per}`} value={m.provider_cost_30d} fmt={inr} delta={<Delta now={m.provider_cost_30d} prev={prev?.provider_cost} goodUp={false} />}
                      sub={`margin ex-GST ${inr(m.revenue_ex_gst_30d - m.provider_cost_30d)}`} />
                <Tile i={3} label="Cost per hour of video" value={m.cost_per_hour} fmt={inr} sub="price is ₹500 per hour" />
                <Tile i={4} label="Accounts" value={d.customers.accounts} fmt={(n) => (n == null ? '—' : String(Math.round(n)))}
                      sub={`${d.customers.signups_7d} new this week · ${d.customers.paying_30d} paying`} />
                <Tile i={5} label={`Hours dubbed, ${per}`} value={d.jobs.hours_dubbed_30d} fmt={hrs} delta={<Delta now={d.jobs.hours_dubbed_30d} prev={prev?.hours} />}
                      sub={`${d.jobs.done_30d} dubs done`} />
                <Tile i={6} label="Success rate" value={d.jobs.success_rate} fmt={(n) => (n == null ? '—' : `${n.toFixed(1)}%`)} warn={d.jobs.success_rate != null && d.jobs.success_rate < 90}
                      sub={`${d.jobs.failed_30d} failed`} />
                <Tile i={7} label="Avg dub time" value={d.jobs.avg_minutes} fmt={(n) => (n == null ? '—' : `${n.toFixed(1)} min`)}
                      sub={`${d.live.running.length} running · ${d.live.queued} queued`} />
            </div>

            <Panel i={0} title="Live now" note={d.live.watchdog_restarts.length ? `last watchdog action: ${d.live.watchdog_restarts[d.live.watchdog_restarts.length - 1]}` : 'no watchdog restarts'}>
                {d.live.running.length === 0 ? <p className="text-xs text-text-muted">No dub running right now · {d.live.queued} queued.</p> : (
                    <ul className="space-y-2">
                        {d.live.running.map((j) => (
                            <li key={j.id} className="text-xs">
                                <div className="flex justify-between"><span>{j.id} · {j.step || 'working'}</span><span className="tabular-nums">{j.progress}%</span></div>
                                <div className="h-1.5 rounded-full bg-white/5 mt-1 overflow-hidden"><div className="h-1.5 rounded-full bg-emerald-400" style={{ width: `${j.progress}%`, transition: 'width .8s ease' }} /></div>
                            </li>
                        ))}
                    </ul>
                )}
            </Panel>

            <Panel i={1} title="Revenue vs provider cost" note={per}>
                <LineChart rows={m.daily} a="revenue" b="provider_cost" colors={['#22c55e', '#f59e0b']} fmt={inr} />
            </Panel>

            <div className="grid md:grid-cols-2 gap-4">
                <Panel i={2} title="Customers' prepaid time" note="all time">
                    <div className="grid grid-cols-2 gap-2 text-xs">
                        <div>Sold <b className="text-text-primary tabular-nums">{hrs(d.time.sold_sec)}</b></div>
                        <div>Free samples <b className="text-text-primary tabular-nums">{hrs(d.time.free_sec)}</b></div>
                        <div>Used <b className="text-text-primary tabular-nums">{hrs(d.time.used_sec)}</b></div>
                        <div>Refunded <b className="text-text-primary tabular-nums">{hrs(d.time.refunded_sec)}</b></div>
                        <div className="col-span-2">Still owed to customers <b className="text-text-primary tabular-nums">{hrs(d.time.unused_sec)}</b></div>
                    </div>
                    <StackedBars rows={d.time_daily} keys={['hours']} colors={{ hours: '#60a5fa' }} unit={hrs} />
                </Panel>
                <Panel i={3} title="Where customer time was used" note={per}>
                    {Object.entries(d.time_where).map(([dim, items]) => (
                        <div key={dim} className="space-y-1">
                            <div className="text-[11px] uppercase text-text-muted">{dim}</div>
                            <HBars items={items.map((x, i) => ({ name: x.name, value: x.hours, color: SERIES[i % SERIES.length] }))} unit={hrs} />
                        </div>
                    ))}
                </Panel>
            </div>

            <Panel i={4} title="Provider spend per day" note={<>{pv.estimate_note}</>}>
                <div className="flex flex-wrap gap-4 text-xs">
                    <span>Today <b className="text-text-primary tabular-nums">{inr(pv.spent.today)}</b></span>
                    <span>7 days <b className="text-text-primary tabular-nums">{inr(pv.spent['7d'])}</b></span>
                    <span>30 days <b className="text-text-primary tabular-nums">{inr(pv.spent['30d'])}</b></span>
                    <span>Failed calls <b className={`tabular-nums ${pv.failed_calls ? 'text-error' : 'text-text-primary'}`}>{pv.failed_calls}</b></span>
                </div>
                <StackedBars rows={pv.daily} keys={providers} colors={PROVIDER_COLORS} unit={inr} />
            </Panel>

            <div className="grid md:grid-cols-2 gap-4">
                <Panel i={5} title="Share of provider spend" note={per}>
                    <Donut items={provTotals} fmt={inr} />
                </Panel>
                <Panel i={6} title="Where provider credit goes" note="by stage">
                    <HBars items={pv.by_stage.map((r) => ({ name: `${r.provider} · ${r.stage} (${r.calls} calls)`, value: r.cost_inr, color: PROVIDER_COLORS[r.provider] }))} unit={inr} />
                </Panel>
            </div>

            <div className="grid md:grid-cols-2 gap-4">
                <Panel i={7} title="Credit left" note={lowCredit ? <span className="text-error">low credit</span> : 'from your recorded top-ups'}>
                    {Object.keys(pv.balances).length === 0 ? <p className="text-xs text-text-muted">Record a top-up to track what is left.</p> : (
                        <HBars items={Object.entries(pv.balances).map(([p, b]) => ({ name: `${p}: ${inr(b.left_inr)} left of ${inr(b.topped_up_inr)}`, value: Math.max(0, b.left_inr), color: b.left_inr < 500 ? '#ef4444' : PROVIDER_COLORS[p] }))} unit={inr} />
                    )}
                    <button onClick={topup} className="text-xs px-3 py-1.5 rounded-lg border border-white/10 hover:bg-white/5 transition-colors">Record a top-up</button>
                </Panel>
                <Panel i={8} title="Most expensive dubs" note="provider cost per job">
                    <HBars items={pv.by_job.slice(0, 8).map((j) => ({ name: j.job_id, value: j.cost_inr, color: '#f59e0b' }))} unit={inr} />
                </Panel>
            </div>

            {d.jobs.fail_reasons.length > 0 && (
                <Panel i={9} title="Why dubs failed" note={per}>
                    <HBars items={d.jobs.fail_reasons.map((r) => ({ name: r.reason, value: r.count, color: '#ef4444' }))} unit={(n) => String(n)} />
                </Panel>
            )}

            <Panel i={10} title="Customers" note="emails masked · Show is logged with a reason">
                <div className="overflow-x-auto">
                    <table className="w-full text-xs">
                        <thead className="text-text-muted text-left"><tr><th className="pr-2 font-normal">Email</th><th className="pr-2 font-normal">Joined</th><th className="pr-2 font-normal">Bought</th><th className="pr-2 font-normal">Used</th><th className="pr-2 font-normal">Last active</th><th /></tr></thead>
                        <tbody>{(showAll ? d.customer_list : d.top_customers).map((c) => <CustomerRow key={c.id} c={c} token={token} />)}</tbody>
                    </table>
                </div>
                <div className="flex gap-4 flex-wrap">
                    <button onClick={() => setShowAll(!showAll)} className="text-xs underline text-text-muted hover:text-text-primary">{showAll ? 'Top 10 by use' : `All ${d.customer_list.length}`}</button>
                    <button onClick={async () => {
                        const r = await fetch('/api/admin/totals.csv', { headers: { 'x-admin-token': token }, credentials: 'include' });
                        const url = URL.createObjectURL(await r.blob()); const a = document.createElement('a'); a.href = url; a.download = 'videodub-totals.csv'; a.click(); URL.revokeObjectURL(url);
                    }} className="text-xs underline text-text-muted hover:text-text-primary">Download totals (CSV, no personal data)</button>
                </div>
            </Panel>

            <Panel i={11} title="Admin activity log" note="last 20">
                <ul className="text-[11px] space-y-0.5 text-text-muted">
                    {d.audit.map((a, i) => <li key={i}>{new Date(a.ts * 1000).toLocaleString('en-IN')} · {a.action}{a.target ? ` · ${a.target}` : ''}{a.reason ? ` · ${a.reason}` : ''}</li>)}
                </ul>
            </Panel>
        </div>
    );
}
