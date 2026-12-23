import Link from 'next/link';
import type { Metadata } from 'next';
import { notFound } from 'next/navigation';
import { POSTS, postBySlug } from '@/lib/blog';

export function generateStaticParams() {
    return POSTS.map((p) => ({ slug: p.slug }));
}

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }): Promise<Metadata> {
    const p = postBySlug((await params).slug);
    if (!p) return {};
    return {
        title: `${p.title} · VideoDub`,
        description: p.description,
        robots: p.draft ? { index: false, follow: false } : undefined,
        openGraph: { title: p.title, description: p.description, type: 'article' },
    };
}

export default async function PostPage({ params }: { params: Promise<{ slug: string }> }) {
    const p = postBySlug((await params).slug);
    if (!p) notFound();
    return (
        <article className="max-w-3xl mx-auto p-6 space-y-5">
            {p.draft && <p className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-2 text-xs text-amber-200">Draft: not listed or shown to search engines yet.</p>}
            <Link href="/blog" className="text-xs underline text-text-muted">← Blog</Link>
            <h1 className="text-2xl font-semibold text-text-primary">{p.title}</h1>
            <p className="text-xs text-text-muted">{p.date}</p>
            {p.sections.map((s, i) => (
                <section key={i} className="space-y-2">
                    {s.heading && <h2 className="text-lg font-semibold text-text-primary">{s.heading}</h2>}
                    {s.paragraphs.map((t, j) => <p key={j} className="text-sm leading-relaxed">{t}</p>)}
                    {s.list && <ul className="list-disc ml-5 text-sm space-y-1">{s.list.map((t, j) => <li key={j}>{t}</li>)}</ul>}
                </section>
            ))}
            <div className="rounded-xl border border-primary/40 bg-primary/10 p-4 text-sm">
                Try VideoDub: 5 free minutes for every new account. <Link href="/pricing" className="underline">See pricing</Link>
            </div>
        </article>
    );
}
