import Link from 'next/link';
import type { Metadata } from 'next';
import { published } from '@/lib/blog';

export const metadata: Metadata = {
    title: 'Blog · VideoDub',
    description: 'Guides for creators dubbing English videos into Hindi.',
};

export default function BlogIndex() {
    const posts = published();
    return (
        <div className="max-w-3xl mx-auto p-6 space-y-6">
            <h1 className="text-2xl font-semibold text-text-primary">Blog</h1>
            {posts.length === 0 ? <p className="text-sm text-text-muted">First articles coming soon.</p> : (
                <ul className="space-y-4">
                    {posts.map((p) => (
                        <li key={p.slug} className="rounded-xl border border-border bg-card/40 p-4">
                            <Link href={`/blog/${p.slug}`} className="text-lg font-medium text-text-primary underline-offset-2 hover:underline">{p.title}</Link>
                            <p className="text-sm mt-1">{p.description}</p>
                            <p className="text-xs text-text-muted mt-1">{p.date}</p>
                        </li>
                    ))}
                </ul>
            )}
        </div>
    );
}
