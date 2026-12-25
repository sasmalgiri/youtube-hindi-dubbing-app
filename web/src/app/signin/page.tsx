'use client';

import { useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { emailStart, emailVerify, googleSignIn, reviewerEnabled, reviewerSignIn } from '@/lib/api';
import { refreshAuth, useAuth } from '@/hooks/useAuth';

declare global {
    interface Window {
        google?: {
            accounts: {
                id: {
                    initialize: (o: { client_id: string; callback: (r: { credential: string }) => void }) => void;
                    renderButton: (el: HTMLElement, o: Record<string, unknown>) => void;
                };
            };
        };
    }
}

export default function SignInPage() {
    const router = useRouter();
    const { user, config, loaded } = useAuth();
    const [email, setEmail] = useState('');
    const [code, setCode] = useState('');
    const [stage, setStage] = useState<'email' | 'code'>('email');
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [info, setInfo] = useState<string | null>(null);
    const [agreed, setAgreed] = useState(false);
    const agreedRef = useRef(false);     // read by the Google callback, which is set up once
    const googleRef = useRef<HTMLDivElement>(null);
    const [revOn, setRevOn] = useState(false);
    const [revOpen, setRevOpen] = useState(false);
    const [revEmail, setRevEmail] = useState('');
    const [revPw, setRevPw] = useState('');
    useEffect(() => { reviewerEnabled().then((r) => setRevOn(!!r.enabled)).catch(() => {}); }, []);
    const reviewerLogin = async (e: React.FormEvent) => {
        e.preventDefault();
        setBusy(true); setError(null);
        try { await reviewerSignIn(revEmail, revPw, agreed); await done(); }
        catch (err) { setError(err instanceof Error ? err.message : 'Sign-in failed'); }
        finally { setBusy(false); }
    };

    const done = async () => {
        await refreshAuth();
        router.push('/');
    };

    // Google Identity Services button, only when the server has a client id
    useEffect(() => {
        const cid = config?.google_client_id;
        if (!cid || !googleRef.current) return;
        const render = () => {
            if (!window.google || !googleRef.current) return;
            window.google.accounts.id.initialize({
                client_id: cid,
                callback: async (r) => {
                    setBusy(true); setError(null);
                    if (config?.required && !agreedRef.current) { setError('Please tick the box to agree to the privacy notice and terms first.'); return; }
                    try { await googleSignIn(r.credential, agreedRef.current); await done(); }
                    catch (e) { setError(e instanceof Error ? e.message : 'Google sign-in failed'); }
                    finally { setBusy(false); }
                },
            });
            window.google.accounts.id.renderButton(googleRef.current, { theme: 'filled_black', size: 'large', width: 320, text: 'continue_with' });
        };
        if (window.google) { render(); return; }
        const s = document.createElement('script');
        s.src = 'https://accounts.google.com/gsi/client';
        s.async = true;
        s.onload = render;
        document.head.appendChild(s);
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [config?.google_client_id]);

    const sendCode = async (e: React.FormEvent) => {
        e.preventDefault();
        setBusy(true); setError(null); setInfo(null);
        try {
            await emailStart(email, agreed);
            setStage('code');
            setInfo(config?.email_is_local_log
                ? 'Desktop mode: the code is printed in the backend window/log (no email is sent).'
                : `We sent a 6-digit code to ${email}. It expires in 10 minutes.`);
        } catch (err) {
            setError(err instanceof Error ? err.message : 'Could not send the code');
        } finally { setBusy(false); }
    };

    const verify = async (e: React.FormEvent) => {
        e.preventDefault();
        setBusy(true); setError(null);
        try { await emailVerify(email, code); await done(); }
        catch (err) { setError(err instanceof Error ? err.message : 'Sign-in failed'); }
        finally { setBusy(false); }
    };

    if (loaded && user) {
        return (
            <main className="max-w-md mx-auto px-4 py-16 text-center space-y-4">
                <p className="text-text-primary">Signed in as <strong>{user.email}</strong>.</p>
                <Link href="/" className="btn-primary inline-block px-6 py-2">Continue</Link>
            </main>
        );
    }

    return (
        <main className="max-w-md mx-auto px-4 py-16 space-y-6">
            <div>
                <h1 className="text-2xl font-semibold text-text-primary">Sign in</h1>
                <p className="text-sm text-text-muted mt-1">
                    {config?.required ? 'Sign in to dub videos, see your jobs and your balance.' : 'Optional on this desktop app: your jobs stay on this PC either way.'}
                </p>
            </div>

            {config?.required && (
                <label className="glass-card p-4 flex gap-3 items-start text-xs cursor-pointer" data-testid="consent">
                    <input type="checkbox" className="mt-0.5" checked={agreed}
                        onChange={(e) => { setAgreed(e.target.checked); agreedRef.current = e.target.checked; }} />
                    <span>
                        I am 18 or older and I agree to the <Link href="/legal#terms" target="_blank" className="underline">Terms</Link> and
                        the <Link href="/legal#privacy" target="_blank" className="underline">Privacy notice</Link>. I consent to VideoDub
                        processing my email, uploads and payment records to make my dubs, including sending my video&apos;s audio and text to
                        Groq, OpenAI and Sarvam AI, some of them outside India. I can withdraw consent at any time by deleting my account.
                    </span>
                </label>
            )}

            {config?.google_client_id && (
                <div className="glass-card p-4 flex justify-center">
                    <div ref={googleRef} aria-label="Continue with Google" />
                </div>
            )}

            {config?.email ? (
                <div className="glass-card p-4 space-y-3">
                    {stage === 'email' ? (
                        <form onSubmit={sendCode} className="space-y-3">
                            <label htmlFor="email" className="block text-xs font-medium text-text-muted">Email</label>
                            <input id="email" type="email" required autoComplete="email" value={email}
                                onChange={(e) => setEmail(e.target.value)} className="input-field w-full px-3 py-2 text-sm" />
                            <button type="submit" disabled={busy || !email || (!!config?.required && !agreed)} className="btn-primary w-full py-2.5 text-sm">
                                {busy ? 'Sending…' : 'Email me a code'}
                            </button>
                        </form>
                    ) : (
                        <form onSubmit={verify} className="space-y-3">
                            <label htmlFor="code" className="block text-xs font-medium text-text-muted">6-digit code for {email}</label>
                            <input id="code" inputMode="numeric" pattern="[0-9]{6}" maxLength={6} required autoComplete="one-time-code"
                                value={code} onChange={(e) => setCode(e.target.value.replace(/\D/g, ''))}
                                className="input-field w-full px-3 py-2 text-lg tracking-[0.4em] text-center" />
                            <button type="submit" disabled={busy || code.length !== 6} className="btn-primary w-full py-2.5 text-sm">
                                {busy ? 'Checking…' : 'Sign in'}
                            </button>
                            <button type="button" onClick={() => { setStage('email'); setCode(''); setInfo(null); }}
                                className="w-full text-xs text-text-muted hover:text-text-primary">Use a different email / send a new code</button>
                        </form>
                    )}
                </div>
            ) : loaded && !config?.google_client_id ? (
                <p className="text-sm text-text-muted">Sign-in is not configured on this server.</p>
            ) : null}

            {revOn && (
                <div className="glass-card p-4 space-y-3" data-testid="reviewer">
                    {!revOpen ? (
                        <button type="button" onClick={() => setRevOpen(true)} className="w-full text-xs text-text-muted hover:text-text-primary">
                            Payment-provider reviewer? Sign in with email and password
                        </button>
                    ) : (
                        <form onSubmit={reviewerLogin} className="space-y-3">
                            <p className="text-xs text-text-muted">For the payment provider&apos;s website review only. Customers sign in with an email code above.</p>
                            <label htmlFor="rev-email" className="block text-xs font-medium text-text-muted">Reviewer email</label>
                            <input id="rev-email" type="email" required autoComplete="username" value={revEmail}
                                onChange={(e) => setRevEmail(e.target.value)} className="input-field w-full px-3 py-2 text-sm" />
                            <label htmlFor="rev-pw" className="block text-xs font-medium text-text-muted">Password</label>
                            <input id="rev-pw" type="password" required autoComplete="current-password" value={revPw}
                                onChange={(e) => setRevPw(e.target.value)} className="input-field w-full px-3 py-2 text-sm" />
                            <button type="submit" disabled={busy || !revEmail || !revPw || (!!config?.required && !agreed)} className="btn-primary w-full py-2.5 text-sm">
                                {busy ? 'Signing in…' : 'Reviewer sign-in'}
                            </button>
                        </form>
                    )}
                </div>
            )}

            {info && <p role="status" className="text-sm text-text-muted">{info}</p>}
            {error && <p role="alert" className="text-sm text-red-300">{error}</p>}
        </main>
    );
}
