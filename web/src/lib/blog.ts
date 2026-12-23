// Blog posts. `draft: true` = reachable by direct link for the owner to check,
// marked "Draft", kept out of the blog list, the sitemap and search engines.
export interface Post {
    slug: string;
    title: string;
    description: string;
    date: string;          // YYYY-MM-DD
    draft: boolean;
    sections: { heading?: string; paragraphs: string[]; list?: string[] }[];
}

export const POSTS: Post[] = [
    {
        slug: 'add-hindi-audio-track-youtube',
        title: 'How to add a Hindi audio track to your YouTube video',
        description: 'Reach Hindi-speaking viewers without a second channel: dub your video into Hindi and add it as an extra audio track in YouTube Studio.',
        date: '2026-12-23',
        draft: true,
        sections: [
            { paragraphs: [
                'Hindi is one of the most-watched languages on YouTube, and many viewers who understand some English still prefer to watch in Hindi. YouTube lets you add more than one audio track to the same video, so viewers can pick Hindi from the settings menu while your views, comments and likes stay in one place.',
            ] },
            { heading: 'Step 1: get your video file', paragraphs: [
                'Open YouTube Studio, go to Content, click the three dots next to the video and choose Download. You get the original MP4.',
            ] },
            { heading: 'Step 2: dub it into Hindi', paragraphs: [
                'Upload the file to VideoDub and choose Hindi. The speech is transcribed, translated into natural Hindi that fits the original timing, and voiced. You can pick one voice, or a separate male or female voice for each speaker, at the same price. Download the Hindi audio or the dubbed video when it finishes.',
            ] },
            { heading: 'Step 3: add the track in YouTube Studio', paragraphs: [
                'In YouTube Studio open the video, go to Languages, add Hindi and upload the dubbed audio as the Hindi track. Multi-language audio is being rolled out by YouTube to more channels; if you do not see the option yet, you can publish the Hindi version as its own video instead.',
            ] },
            { heading: 'Tips', paragraphs: [], list: [
                'Watch the whole Hindi version once before you publish it: AI translation and voices can make mistakes.',
                'Translate the title and description too, so Hindi viewers can find the video.',
                'Start with your most popular videos; they have already proved the topic works.',
            ] },
        ],
    },
    {
        slug: 'english-to-hindi-dubbing-cost',
        title: 'English to Hindi dubbing: what it costs and how it works',
        description: 'Studio dubbing, freelancers or AI: a plain comparison of cost, speed and quality for creators dubbing English videos into Hindi.',
        date: '2026-12-23',
        draft: true,
        sections: [
            { paragraphs: [
                'Dubbing used to mean a studio, voice actors and days of work. For many creators that was too expensive for anything but their biggest videos. AI dubbing changes the price, but it is worth knowing what you get at each level.',
            ] },
            { heading: 'Studio or voice actors', paragraphs: [
                'Best for films, ads and anything where acting matters. It is also the most expensive and slowest option, usually priced per minute and taking days.',
            ] },
            { heading: 'AI dubbing', paragraphs: [
                'Software transcribes the speech, translates it and voices it with a synthetic Hindi voice. It takes minutes and costs a fraction of a studio. It suits talking videos well: explainers, reviews, tutorials, vlogs and courses.',
                'VideoDub costs ₹500 per hour of video, GST included, and every new account gets 5 free minutes to try it. The exact price is shown before each dub, and failed dubs cost nothing.',
            ] },
            { heading: 'What AI dubbing does not do yet', paragraphs: [], list: [
                'It does not keep your background music: the Hindi voice replaces the soundtrack.',
                'It does not clone your own voice or move lips to match.',
                'It can mistranslate names, slang or words it misheard, so always watch the result before publishing.',
            ] },
        ],
    },
    {
        slug: 'download-your-video-from-youtube-studio',
        title: 'How to download your own video from YouTube Studio',
        description: 'Get the original file of any video on your channel in a minute, straight from YouTube Studio, on a computer.',
        date: '2026-12-23',
        draft: true,
        sections: [
            { paragraphs: [
                'If you no longer have the original file of a video you uploaded, YouTube Studio lets you download it again. You need to be signed in to the channel that owns the video.',
            ] },
            { heading: 'Steps', paragraphs: [], list: [
                'Open studio.youtube.com on a computer and sign in to your channel.',
                'Click Content in the left menu.',
                'Hover over the video, click the three dots (Options) and choose Download.',
                'The MP4 is saved to your Downloads folder.',
            ] },
            { heading: 'Good to know', paragraphs: [
                'Very long videos may take a while to prepare. The download is the version YouTube stores, usually up to 720p or 1080p, which is fine for dubbing. Only download videos from your own channel.',
            ] },
        ],
    },
];

export const published = () => POSTS.filter((p) => !p.draft).sort((a, b) => b.date.localeCompare(a.date));
export const postBySlug = (slug: string) => POSTS.find((p) => p.slug === slug);
