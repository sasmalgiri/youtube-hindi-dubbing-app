import Link from 'next/link';

export const metadata = { title: 'Contact · VideoDub' };

export default function ContactPage() {
    return (
        <main className="max-w-3xl mx-auto px-4 py-8 space-y-3 text-sm">
            <h1 className="text-2xl font-semibold text-text-primary">Contact us</h1>
            <p>VideoDub is run by ECOSANSKRITI INNOVATIONS (OPC) PRIVATE LIMITED, GSTIN 19AAICE8830D1ZJ.</p>
            <p><strong>Grievance officer:</strong> Shirshendu Sasmal, Director</p>
            <p><strong>Phone:</strong> +91 99602 70472 (Monday to Saturday, 10:00 to 18:00 IST)</p>
            <p><strong>Email:</strong> contact@ecosanskritiinnovations.co.in (we reply within 48 hours)</p>
            <p><strong>Address:</strong> Khatian No 4176, Tarapada Maji Barir, Opposite Bari, Bistu Bati Para, Tarakeswar, Champadanga, Dist. Hooghly, West Bengal 712401, India</p>
            <p>Complaints, refunds and delivery: see <Link href="/legal#grievance" className="underline">grievance officer and contact</Link> and <Link href="/legal#refunds" className="underline">refunds and delivery</Link>.</p>
        </main>
    );
}
