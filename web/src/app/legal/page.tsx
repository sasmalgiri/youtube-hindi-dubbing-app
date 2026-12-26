import Link from 'next/link';

export const metadata = { title: 'Terms, refunds and privacy · VideoDub' };

const UPDATED = '23 December 2026';
const COMPANY = 'ECOSANSKRITI INNOVATIONS (OPC) PRIVATE LIMITED';
const ADDRESS = 'Khatian No 4176, Tarapada Maji Barir, Opposite Bari, Bistu Bati Para, Tarakeswar, Champadanga, Dist. Hooghly, West Bengal 712401, India';
const GSTIN = '19AAICE8830D1ZJ';
const EMAIL = 'contact@ecosanskritiinnovations.co.in';

function H({ id, children }: { id?: string; children: React.ReactNode }) {
    return <h2 id={id} className="text-lg font-semibold text-text-primary pt-2">{children}</h2>;
}

/** Written from what the service actually does. Follows the Consumer Protection (E-Commerce) Rules 2020,
 *  IT Rules 2021 and the DPDP Act 2023 / DPDP Rules 2025 as the owner understands them; have a lawyer review it. */
export default function LegalPage() {
    return (
        <main className="max-w-3xl mx-auto px-4 py-8 space-y-4 text-sm text-text-secondary leading-relaxed">
            <div>
                <Link href="/" className="text-xs text-text-muted hover:text-text-primary">← Back</Link>
                <h1 className="text-2xl font-semibold text-text-primary mt-1">Terms, refunds and privacy</h1>
                <p className="text-xs text-text-muted mt-1">Last updated {UPDATED}</p>
                <nav className="mt-3 flex flex-wrap gap-4 text-xs">
                    <a href="#terms" className="underline">User agreement</a><a href="#disclaimer" className="underline">Disclaimers</a>
                    <a href="#refunds" className="underline">Refunds and delivery</a><a href="#privacy" className="underline">Privacy notice (DPDP)</a>
                    <a href="#grievance" className="underline">Grievance officer and contact</a>
                </nav>
            </div>

            {/* ───────────────────────── USER AGREEMENT ───────────────────────── */}
            <H id="terms">1. User agreement</H>
            <p><strong>Who we are.</strong> VideoDub is run by {COMPANY} (&quot;we&quot;, &quot;us&quot;), {ADDRESS}. GSTIN {GSTIN}. Email {EMAIL}.
                By creating an account or buying time you agree to this agreement. If you do not agree, do not use the service.</p>
            <p><strong>Who may use it.</strong> You must be 18 or older and able to make a binding contract. If you use VideoDub for a business,
                you confirm you may bind that business.</p>
            <p><strong>What we provide.</strong> An AI service that transcribes the speech in a video you upload, translates it into the language
                you choose and voices it with synthetic voices, giving you a dubbed video and subtitles to download. We do not keep your background
                music and do not clone voices or lip-sync.</p>
            <p><strong>Your content and your promises.</strong> You keep all rights in what you upload and in the dubs we make for you. Before every dub
                you confirm, and you promise, that you own the video or have every permission needed (from the copyright owner and from every person
                whose voice or image appears) to dub it and to use the dub as you intend. We keep a dated record of that confirmation.
                You give us a limited permission to process your content only to make your dubs. We never use it to train AI models.</p>
            <p><strong>Not allowed.</strong> You must not upload or create: content you have no rights to; anything that impersonates a real person or
                misleads people into thinking a real person said something they did not; content that is unlawful, defamatory, obscene, hateful, that
                harms children, threatens India&apos;s unity, security or public order, or breaks Rule 3 of the IT Rules 2021; malware; or anything meant
                to get around YouTube&apos;s or any platform&apos;s rights-protection systems. You must not resell the service, attack it, scrape it or use
                more than one account to get extra free time. We may refuse a job, remove content and suspend or close accounts that break these rules,
                and report unlawful content to the authorities where the law requires.</p>
            <p><strong>Labelling AI content.</strong> Dubs are synthetic (AI-generated) audio. When you publish a dub, you are responsible for labelling
                it as AI-generated or altered content where the law or the platform requires it (for example YouTube&apos;s disclosure for altered or
                synthetic content).</p>
            <p><strong>Copyright complaints.</strong> If you believe a dub on our servers infringes your rights, email the grievance officer (section 5)
                with the job or account details and proof of your rights. We act on valid complaints as required by law, usually by removing the files
                and suspending the account.</p>
            <p><strong>Prepaid time.</strong> You buy prepaid time in packs. One hour covers one hour of source video in one target language. Paid time
                does not expire. Prices include GST and are shown before you pay and on your tax invoice. Each new account gets a one-time free sample
                (shown on the pricing page); it has no cash value and is not refundable.</p>
            <p><strong>Launch places.</strong> During launch we accept a limited number of accounts (shown live on the pricing page). People who sign up
                when it is full join a waitlist; we let them in as places open.</p>
            <p><strong>Files are kept for 24 hours.</strong> Your uploads and finished dubs are deleted automatically 24 hours after they are made.
                Download your dub as soon as it is ready. We cannot recover deleted files and are not responsible for files you did not download in time.</p>
            <p><strong>Indemnity.</strong> You will compensate us for losses, claims and reasonable legal costs that arise because you broke this
                agreement, uploaded content you had no rights to, or published a dub unlawfully.</p>
            <p><strong>Liability.</strong> To the extent the law allows, we are not liable for indirect or consequential loss (such as lost earnings,
                views, channel strikes or demonetisation), and our total liability to you for any claim is limited to the amount you paid us in the
                12 months before the claim. Nothing here limits liability that cannot be limited by law, or your rights under the Consumer Protection
                Act 2019.</p>
            <p><strong>Suspension and closing.</strong> You can close your account at any time (section 4). We may suspend or close an account that breaks
                this agreement; if we close it without your fault, we refund your unused paid time.</p>
            <p><strong>Law and disputes.</strong> This agreement is governed by the laws of India. Please contact the grievance officer first; we try to
                resolve every complaint within one month. Courts at Hooghly, West Bengal have jurisdiction, without taking away your right to approach a
                consumer commission.</p>
            <p><strong>Changes.</strong> We will tell you by email and on this page before material changes take effect. Time already bought keeps the
                price you paid. If a change affects how we use your personal data, we will ask for your consent again where the law requires.</p>

            {/* ───────────────────────── DISCLAIMERS ───────────────────────── */}
            <H id="disclaimer">2. Disclaimers</H>
            <ul className="list-disc ml-5 space-y-1.5">
                <li><strong>AI output can be wrong.</strong> Transcription, translation and voices are produced by machines and can mishear, mistranslate
                    names or numbers, or sound unnatural. Watch every dub before you publish it. You are responsible for what you publish.</li>
                <li><strong>No guarantee of results.</strong> We do not promise more views, income, subscribers or acceptance by YouTube or any platform.</li>
                <li><strong>Not legal clearance.</strong> Dubbing a video does not give you any rights in it. Make sure you own it or have permission.</li>
                <li><strong>Availability.</strong> The service is provided &quot;as is&quot;. We aim to keep it running but do not guarantee it will always be
                    available or error-free; jobs may wait in a queue. A failed dub costs nothing (section 3).</li>
                <li><strong>Third-party services.</strong> We rely on Groq, OpenAI, Sarvam AI, Razorpay, Cloudflare and Bluehost. Their outages are outside our control.</li>
                <li><strong>Not affiliated.</strong> VideoDub is not affiliated with or endorsed by YouTube or Google.</li>
            </ul>

            {/* ───────────────────────── REFUNDS ───────────────────────── */}
            <H id="refunds">3. Refunds, cancellation and delivery</H>
            <p><strong>Delivery.</strong> The service is delivered digitally on this website; nothing is shipped. A dub is usually ready within minutes to
                an hour of starting, depending on its length and the queue. You download it from the job page.</p>
            <p><strong>Failed dubs cost nothing.</strong> Time is held when a job starts and only used when the finished dub passes our delivery check (it
                plays, has sound, is the length you paid for and its subtitles are valid). If a job fails, is cancelled before it starts or fails the
                check, the held time returns to your balance automatically.</p>
            <p><strong>Unused packs.</strong> You can ask for a full refund of a pack you have not used at all within 7 days of buying it.</p>
            <p><strong>Partly used packs.</strong> You can ask for a refund of the unused paid time of a pack within 7 days of buying it, worked out
                pro-rata on the price you paid. Time already used, and the free sample, are not refunded.</p>
            <p><strong>Closing your account.</strong> Before you delete your account, email us to get a refund of any unused paid time.</p>
            <p><strong>How refunds are paid.</strong> To your original payment method, usually within 5 to 7 working days after we approve it.</p>
            <p><strong>Chargebacks.</strong> If a payment is disputed with your bank, the time from that payment is removed; time already used shows as
                owed until the dispute is resolved.</p>
            <p><strong>How to ask.</strong> Email {EMAIL} with your receipt number (VD/…). We reply within 48 hours.</p>

            {/* ───────────────────────── PRIVACY (DPDP) ───────────────────────── */}
            <H id="privacy">4. Privacy notice (Digital Personal Data Protection Act, 2023)</H>
            <p>{COMPANY} is the <strong>Data Fiduciary</strong> for the personal data described here. This notice tells you what we collect, why, who
                processes it, how long we keep it and your rights. We ask for your consent to it when you sign in, and we record which version you agreed to and when.</p>

            <p className="font-medium text-text-primary">What we collect, and why</p>
            <div className="overflow-x-auto">
                <table className="w-full text-xs border border-border">
                    <thead><tr className="bg-card/60 text-left"><th className="p-2">Personal data</th><th className="p-2">Purpose</th><th className="p-2">Kept for</th></tr></thead>
                    <tbody>
                        <tr className="border-t border-border"><td className="p-2">Email; name (if you use Google sign-in)</td><td className="p-2">Your account, sign-in codes, receipts, service messages</td><td className="p-2">Until you delete your account</td></tr>
                        <tr className="border-t border-border"><td className="p-2">Sign-in sessions (device/browser name, times)</td><td className="p-2">Keeping you signed in; security</td><td className="p-2">Until they expire or you sign out</td></tr>
                        <tr className="border-t border-border"><td className="p-2">Videos you upload, including voices and faces in them</td><td className="p-2">Making your dub</td><td className="p-2">24 hours, then deleted</td></tr>
                        <tr className="border-t border-border"><td className="p-2">Transcripts, translations, dubbed video, subtitles</td><td className="p-2">Delivering your dub</td><td className="p-2">24 hours, then deleted</td></tr>
                        <tr className="border-t border-border"><td className="p-2">Rights confirmations (what you declared, when)</td><td className="p-2">Evidence for copyright complaints</td><td className="p-2">As long as needed for legal claims</td></tr>
                        <tr className="border-t border-border"><td className="p-2">Billing country, orders, invoices, prepaid-time records</td><td className="p-2">Payments, GST and accounting law</td><td className="p-2">8 years (tax law)</td></tr>
                        <tr className="border-t border-border"><td className="p-2">Your consent record</td><td className="p-2">Proving consent, as the Act requires</td><td className="p-2">As long as the data it covers, plus the period the law requires</td></tr>
                    </tbody>
                </table>
            </div>
            <p>We do not collect card or bank details (Razorpay handles payment), and we do not use advertising or tracking cookies; we use one sign-in cookie.
                We use your data only for the purposes above, never to train AI models, and we never sell it.</p>

            <p className="font-medium text-text-primary">Who processes it for us (Data Processors)</p>
            <ul className="list-disc ml-5 space-y-1">
                <li><strong>Groq</strong> (USA): your video&apos;s audio, for speech-to-text.</li>
                <li><strong>OpenAI</strong> (USA): the transcript text, for translation.</li>
                <li><strong>Sarvam AI</strong> (India): the translated text, for the voice.</li>
                <li><strong>Razorpay</strong> (India): payments.</li>
                <li><strong>Bluehost</strong>: sending sign-in and service emails.</li>
                <li><strong>Cloudflare</strong>: carrying traffic between you and our server.</li>
            </ul>
            <p>Your files are processed and stored on our own server in India. Groq and OpenAI process data outside India, which the DPDP Act allows except
                for countries the Government restricts. Each processor may use the data only to provide its service to us, under its contract with us.</p>

            <p className="font-medium text-text-primary">Who at {COMPANY} can see it</p>
            <p>Only the director, through a protected owner dashboard, for running the service: support, billing, refunds, fraud prevention and
                capacity planning. The dashboard shows totals and masked email addresses; a full email is shown for one customer at a time only
                with a recorded reason, and every such view is logged. It never shows your videos, transcripts or translations. Usage
                records are reduced to daily totals after 90 days. We also record how much of each provider (Groq, OpenAI, Sarvam AI) a dub
                used, without any of its content, to track our costs.</p>

            <p className="font-medium text-text-primary">Your rights</p>
            <ul className="list-disc ml-5 space-y-1">
                <li><strong>Access:</strong> download a summary of your data from your Account page (&quot;Download my data&quot;), or ask us.</li>
                <li><strong>Correction and completion:</strong> ask the grievance officer to correct or complete your data.</li>
                <li><strong>Erasure and withdrawing consent:</strong> delete your account from the Account page. This is as easy as giving consent. We then
                    delete your data, except records the law makes us keep (invoices, payment and tax records, rights confirmations), which we keep linked to
                    an anonymous id. Withdrawing consent does not affect processing done before.</li>
                <li><strong>Grievance redressal:</strong> contact the grievance officer (section 5). We respond within the time the DPDP Rules set
                    (no later than 90 days, and we aim for much sooner).</li>
                <li><strong>Nominee:</strong> you may name a person to exercise your rights if you die or become unable to; email us.</li>
                <li><strong>Complaint to the Board:</strong> if you are not satisfied with our answer, you may complain to the Data Protection Board of India.</li>
            </ul>

            <p className="font-medium text-text-primary">Security and breaches</p>
            <p>We protect your data with encryption in transit (HTTPS), access controls, hashed sign-in codes and limited access to the server. If a personal
                data breach happens, we will inform you and the Data Protection Board of India as the DPDP Act and Rules require.</p>
            <p><strong>Children.</strong> The service is for adults (18+). We do not knowingly process children&apos;s data; if you believe a child has signed up,
                email us and we will delete the account.</p>

            {/* ───────────────────────── GRIEVANCE ───────────────────────── */}
            <H id="grievance">5. Grievance officer and contact</H>
            <p>For complaints about the service, refunds, content, copyright or your personal data:</p>
            <ul className="list-none space-y-1">
                <li><strong>Grievance officer:</strong> Shirshendu Sasmal, Director, {COMPANY}</li>
                <li><strong>Email:</strong> {EMAIL}</li>
                <li><strong>Phone:</strong> +91 99602 70472 (Monday to Saturday, 10:00 to 18:00 IST)</li>
                <li><strong>Address:</strong> {ADDRESS}</li>
            </ul>
            <p>We acknowledge every complaint within 48 hours and resolve it within one month.</p>
        </main>
    );
}
