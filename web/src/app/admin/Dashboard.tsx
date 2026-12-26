'use client';

import { useCallback, useEffect, useState } from 'react';
import { addProviderTopup, getAdminDashboard, revealCustomer, type AdminDashboard, type DashCustomer } from '@/lib/api';

const PROVIDER_COLORS: Record<string, string> = {
    groq: '#f59e0b', openai: '#14b8a6', sarvam: '#a78bfa', gemini: '#60a5fa', elevenlabs: '#f472b6', cerebras: '#94a3b8',
};
const SERIES = ['#60a5fa', '#f59e0b', '#a78bfa', '#14b8a6', '#f472b6', '#94a3b8'];

const inr = (n: number | null | undefined) => (n == null ? '—' : `₹${n.toLocaleString('en-IN', { maximumFractionDigits: n < 100 ? 2 : 0 })}`);
const hrs = (n: number | null | undefined) => (n == null ? '—' : `${n.toLocaleString('en-IN', { maximumFractionDigits: 2 })} h`);
const date = (ts: number) => new Date(ts * 1000).toLocaleDateString('en-IN', { day: 'numeric', month: 'short' });

function Tile({ label, value, sub }: { label: string; value: string; sub?: string }) {
    return (
        <div className="rounded-xl border border-border bg-card/40 p-3">
            <div className="text-[11px] uppercase tracking-wider text-text-muted">{label}</div>
            <div className="text-xl font-semibold text-text-primary mt-1">{value}</div>
            {sub && <div className="text-[11px] text-text-muted mt-0.5">{sub}</div>}
        </div>
    );
}

function Panel({ title, note, children }: { title: string; note?: string; children: React.ReactNode }) {
    return (
        <section className="rounded-xl border border-border bg-card/40 p-4 space-y-3">
            <div className="flex items-baseline justify-between gap-2">
                <h2 className="text-xs uppercase tracking-wider text-text-muted">{title}</h2>
                {note && <span className="text-[11px] text-text-muted">{note}</span>}
            </div>
            {children}
        </section>
    );
}

/** Stacked daily bars. rows: [{day, key1, key2…}], keys with colors. */
function StackedBars({ rows, keys, colors, unit }: { rows: Record<string, number | string>[]; keys: string[]; colors: Record<string, string>; unit: (n: number) => string }) {
    const W = 720, H = 160, pad = 2;
    const totals = rows.map((r) => keys.reduce((a, k) => a + (Number(r[k]) || 0), 0));
    const max = Math.max(1e-9, ...totals);
    const bw = W / Math.max(1, rows.length);
    const [hover, setHover] = useState<number | null>(null);
    if (!rows.length || totals.every((t) => t === 0)) return <p className="text-xs text-text-muted">No data yet.</p>;
    return (
        <div>
            <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-40" role="img" aria-label="Daily chart" onMouseLeave={() => setHover(null)}>
                {rows.map((r, i) => {
                    let y = H;
                    return (
                        <g key={String(r.day)} onMouseEnter={() => setHover(i)}>
                            <rect x={i * bw} y={0} width={bw} height={H} fill="transparent" />
                            {keys.map((k) => {
                                const h = ((Number(r[k]) || 0) / max) * (H - 4);
                                y -= h;
                                return h > 0 ? <rect key={k} x={i * bw + pad} y={y} width={Math.max(1, bw - pad * 2)} height={h} fill={colors[k] || '#94a3b8'} rx={1.5} opacity={hover === null || hover === i ? 1 : 0.45} /> : null;
                            })}
                        </g>
                    );
                })}
            </svg>
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-text-muted mt-1">
                <div className="flex flex-wrap gap-3">
                    {keys.map((k) => <span key={k} className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm" style={{ background: colors[k] }} />{k}</span>)}
                </div>
                <span>{hover !== null ? `${rows[hover].day}: ${keys.map((k) => `${k} ${unit(Number(rows[hover][k]) || 0)}`).join(' · ')}` : `${String(rows[0].day)} → ${String(rows[rows.length - 1].day)} (hover a day)`}</span>
            </div>
        </div>
    );
}

function HBars({ items, unit, color = '#60a5fa' }: { items: { name: string; value: number; color?: string }[]; unit: (n: number) => string; color?: string }) {
    const max = Math.max(1e-9, ...items.map((i) => i.value));
    if (!items.length || items.every((i) => i.value === 0)) return <p className="text-xs text-text-muted">No data yet.</p>;
    return (
        <ul className="space-y-1.5">
            {items.map((i) => (
                <li key={i.name} className="text-xs">
                    <div className="flex justify-between"><span className="text-text-secondary">{i.name}</span><span className="text-text-primary">{unit(i.value)}</span></div>
                    <div className="h-2 rounded bg-white/5 mt-0.5"><div className="h-2 rounded" style={{ width: `${(i.value / max) * 100}%`, background: i.color || color }} /></div>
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
        <tr className="border-t border-white/5">
            <td className="py-1.5 pr-2">{email || c.email} {!email && <button onClick={show} className="ml-1 text-[11px] underline text-text-muted hover:text-text-primary">Show</button>}{err && <span className="text-error ml-1">{err}</span>}</td>
            <td className="pr-2">{date(c.joined)}</td>
            <td className="pr-2">{hrs(c.bought_sec / 3600)}</td>
            <td className="pr-2">{hrs(c.used_sec / 3600)}</td>
            <td className="pr-2">{date(c.last_activity)}</td>
            <td>{c.paying ? 'paying' : ''}</td>
        </tr>
    );
}

export default function Dashboard({ token }: { token: string }) {
    const [d, setD] = useState<AdminDashboard | null>(null);
    const [err, setErr] = useState('');
    const [showAll, setShowAll] = useState(false);
    const load = useCallback(() => {
        getAdminDashboard(token).then((x) => { setD(x); setErr(''); }).catch((e) => setErr(String(e.message || e)));
    }, [token]);
    useEffect(() => { load(); const i = setInterval(load, 60000); return () => clearInterval(i); }, [load]);

    const topup = async () => {
        const provider = window.prompt('Which provider did you top up? (groq, openai, sarvam, gemini)')?.trim().toLowerCase();
        if (!provider) return;
        const amt = Number(window.prompt(`Amount added to ${provider}, in ₹ (convert USD at today's rate)`));
        if (!amt || amt <= 0) return;
        try { await addProviderTopup(token, provider, amt); load(); } catch (e) { alert(e instanceof Error ? e.message : 'Failed'); }
    };

    if (err) return <p role="alert" className="text-error">{err}</p>;
    if (!d) return <p className="text-text-muted">Loading dashboard…</p>;

    const providers = Array.from(new Set(d.providers.daily.flatMap((r) => Object.keys(r).filter((k) => k !== 'day'))));
    const pv = d.providers;
    const margin = d.margin;

    return (
        <div className="space-y-5" data-testid="dashboard">
            {/* Business at a glance */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <Tile label="Revenue today" value={inr(d.revenue.today)} sub={`7 days ${inr(d.revenue['7d'])}`} />
                <Tile label="Revenue 30 days" value={inr(d.revenue['30d'])} sub={`GST ${inr(d.revenue.gst_30d)} · refunds ${inr(d.revenue.refunds_30d)}`} />
                <Tile label="Provider cost 30 days" value={inr(margin.provider_cost_30d)} sub={`margin ex-GST ${inr(margin.revenue_ex_gst_30d - margin.provider_cost_30d)}`} />
                <Tile label="Cost per hour of video" value={inr(margin.cost_per_hour)} sub="vs ₹500 price" />
                <Tile label="Accounts" value={String(d.customers.accounts)} sub={`${d.customers.signups_7d} new this week · ${d.customers.paying_30d} paying`} />
                <Tile label="Hours dubbed 30 days" value={hrs(d.jobs.hours_dubbed_30d)} sub={`${d.jobs.done_30d} dubs done`} />
                <Tile label="Success rate" value={d.jobs.success_rate == null ? '—' : `${d.jobs.success_rate}%`} sub={`${d.jobs.failed_30d} failed`} />
                <Tile label="Avg dub time" value={d.jobs.avg_minutes == null ? '—' : `${d.jobs.avg_minutes} min`} sub={`${d.live.running.length} running · ${d.live.queued} queued`} />
            </div>

            {/* Live */}
            <Panel title="Live now">
                {d.live.running.length === 0 ? <p className="text-xs text-text-muted">No dub running. {d.live.queued} queued.</p> : (
                    <ul className="space-y-1 text-xs">
                        {d.live.running.map((j) => <li key={j.id}>{j.id} · {j.step || 'working'} · {j.progress}% · started {new Date(j.started * 1000).toLocaleTimeString('en-IN')}</li>)}
                    </ul>
                )}
                {d.live.watchdog_restarts.length > 0 && <p className="text-[11px] text-text-muted">Watchdog: {d.live.watchdog_restarts[d.live.watchdog_restarts.length - 1]}</p>}
            </Panel>

            {/* Margin */}
            <Panel title="Revenue vs provider cost, per day" note="30 days">
                <StackedBars rows={margin.daily} keys={['revenue', 'provider_cost']} colors={{ revenue: '#22c55e', provider_cost: '#f59e0b' }} unit={(n) => inr(n)} />
            </Panel>

            {/* Customer time */}
            <div className="grid md:grid-cols-2 gap-4">
                <Panel title="Customers' prepaid time" note="all time">
                    <div className="grid grid-cols-2 gap-2 text-xs">
                        <div>Sold <b className="text-text-primary">{hrs(d.time.sold_sec)}</b></div>
                        <div>Free samples <b className="text-text-primary">{hrs(d.time.free_sec)}</b></div>
                        <div>Used <b className="text-text-primary">{hrs(d.time.used_sec)}</b></div>
                        <div>Refunded <b className="text-text-primary">{hrs(d.time.refunded_sec)}</b></div>
                        <div className="col-span-2">Still owed to customers <b className="text-text-primary">{hrs(d.time.unused_sec)}</b></div>
                    </div>
                    <StackedBars rows={d.time_daily} keys={['hours']} colors={{ hours: '#60a5fa' }} unit={(n) => hrs(n)} />
                </Panel>
                <Panel title="Where customer time was used" note="30 days">
                    {Object.entries(d.time_where).map(([dim, items]) => (
                        <div key={dim} className="space-y-1">
                            <div className="text-[11px] uppercase text-text-muted">{dim}</div>
                            <HBars items={items.map((x, i) => ({ name: x.name, value: x.hours, color: SERIES[i % SERIES.length] }))} unit={(n) => hrs(n)} />
                        </div>
                    ))}
                </Panel>
            </div>

            {/* Provider credits */}
            <Panel title="Provider spend per day" note={pv.estimate_note}>
                <div className="flex flex-wrap gap-4 text-xs">
                    <span>Today <b className="text-text-primary">{inr(pv.spent.today)}</b></span>
                    <span>7 days <b className="text-text-primary">{inr(pv.spent['7d'])}</b></span>
                    <span>30 days <b className="text-text-primary">{inr(pv.spent['30d'])}</b></span>
                    <span>Failed calls <b className="text-text-primary">{pv.failed_calls}</b></span>
                </div>
                <StackedBars rows={pv.daily} keys={providers} colors={PROVIDER_COLORS} unit={(n) => inr(n)} />
            </Panel>
            <div className="grid md:grid-cols-2 gap-4">
                <Panel title="Where provider credit goes" note="30 days">
                    <HBars items={pv.by_stage.map((r) => ({ name: `${r.provider} · ${r.stage} (${r.calls} calls)`, value: r.cost_inr, color: PROVIDER_COLORS[r.provider] }))} unit={(n) => inr(n)} />
                </Panel>
                <Panel title="Credit left (from your top-ups)">
                    {Object.keys(pv.balances).length === 0 ? <p className="text-xs text-text-muted">Add a top-up to track what is left.</p> : (
                        <HBars items={Object.entries(pv.balances).map(([p, b]) => ({ name: `${p}: ${inr(b.left_inr)} left of ${inr(b.topped_up_inr)}`, value: Math.max(0, b.left_inr), color: PROVIDER_COLORS[p] }))} unit={(n) => inr(n)} />
                    )}
                    <button onClick={topup} className="text-xs px-3 py-1.5 rounded-lg border border-white/10 hover:bg-white/5">Record a top-up</button>
                </Panel>
            </div>
            {pv.by_job.length > 0 && (
                <Panel title="Most expensive dubs" note="provider cost per job">
                    <HBars items={pv.by_job.slice(0, 8).map((j) => ({ name: j.job_id, value: j.cost_inr, color: '#f59e0b' }))} unit={(n) => inr(n)} />
                </Panel>
            )}

            {d.jobs.fail_reasons.length > 0 && (
                <Panel title="Why dubs failed" note="30 days">
                    <HBars items={d.jobs.fail_reasons.map((r) => ({ name: r.reason, value: r.count, color: '#ef4444' }))} unit={(n) => String(n)} />
                </Panel>
            )}

            {/* Customers */}
            <Panel title="Customers" note="emails masked; Show is logged with a reason">
                <div className="overflow-x-auto">
                    <table className="w-full text-xs">
                        <thead className="text-text-muted text-left"><tr><th className="pr-2">Email</th><th className="pr-2">Joined</th><th className="pr-2">Bought</th><th className="pr-2">Used</th><th className="pr-2">Last active</th><th /></tr></thead>
                        <tbody>{(showAll ? d.customer_list : d.top_customers).map((c) => <CustomerRow key={c.id} c={c} token={token} />)}</tbody>
                    </table>
                </div>
                <div className="flex gap-3">
                    <button onClick={() => setShowAll(!showAll)} className="text-xs underline text-text-muted">{showAll ? 'Top 10 by use' : `All ${d.customer_list.length}`}</button>
                    <a href="/api/admin/totals.csv" onClick={async (e) => {
                        e.preventDefault();
                        const r = await fetch('/api/admin/totals.csv', { headers: { 'x-admin-token': token }, credentials: 'include' });
                        const url = URL.createObjectURL(await r.blob()); const a = document.createElement('a'); a.href = url; a.download = 'videodub-totals.csv'; a.click(); URL.revokeObjectURL(url);
                    }} className="text-xs underline text-text-muted">Download totals (CSV, no personal data)</a>
                </div>
            </Panel>

            <Panel title="Admin activity log" note="last 20">
                <ul className="text-[11px] space-y-0.5 text-text-muted">
                    {d.audit.map((a, i) => <li key={i}>{new Date(a.ts * 1000).toLocaleString('en-IN')} · {a.action}{a.target ? ` · ${a.target}` : ''}{a.reason ? ` · ${a.reason}` : ''}</li>)}
                </ul>
            </Panel>
        </div>
    );
}
