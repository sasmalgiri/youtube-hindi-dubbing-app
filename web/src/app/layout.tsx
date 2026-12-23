import './globals.css';
import type { Metadata } from 'next';
import Sidebar from '@/components/Sidebar';

export const metadata: Metadata = {
    title: 'VideoDub',   // desktop.py FRONTEND_TITLE identifies our server by this; keep them equal
    description: 'English to Hindi video dubbing for creators: upload your video, get a natural Hindi voice track timed to the original. 5 free minutes.',
    metadataBase: new URL(process.env.NEXT_PUBLIC_SITE_URL || 'https://app.videodub.download'),
    openGraph: { siteName: 'VideoDub', type: 'website' },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
    return (
        <html lang="en">
            <body className="bg-background text-text-primary">
                <div className="flex min-h-screen">
                    <Sidebar />
                    <main className="flex-1 min-w-0 pt-14 md:pt-0 md:ml-64">
                        {children}
                    </main>
                </div>
            </body>
        </html>
    );
}
