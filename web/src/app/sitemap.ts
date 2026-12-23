import type { MetadataRoute } from 'next';
import { published } from '@/lib/blog';

const SITE = process.env.NEXT_PUBLIC_SITE_URL || 'https://app.videodub.download';

export default function sitemap(): MetadataRoute.Sitemap {
    const pages = ['', '/pricing', '/blog', '/legal', '/contact'].map((p) => ({ url: `${SITE}${p}`, changeFrequency: 'weekly' as const }));
    return [...pages, ...published().map((p) => ({ url: `${SITE}/blog/${p.slug}`, lastModified: p.date }))];
}
