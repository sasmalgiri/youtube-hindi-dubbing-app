import type { MetadataRoute } from 'next';

const SITE = process.env.NEXT_PUBLIC_SITE_URL || 'https://app.videodub.download';

export default function robots(): MetadataRoute.Robots {
    return {
        rules: { userAgent: '*', allow: '/', disallow: ['/admin', '/account', '/jobs', '/history', '/create', '/api/'] },
        sitemap: `${SITE}/sitemap.xml`,
    };
}
