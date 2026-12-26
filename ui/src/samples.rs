use crate::tracer_client::Preset;

pub const PHOTO_JPG: &[u8] = include_bytes!("../assets/ladang-poppies.jpg");

pub const SENJA_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="675" viewBox="0 0 900 675">
<defs>
<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#141838"/><stop offset=".3" stop-color="#472968"/><stop offset=".55" stop-color="#ad3f6d"/><stop offset=".76" stop-color="#f0794d"/><stop offset="1" stop-color="#ffc66d"/></linearGradient>
<linearGradient id="lake" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#f39a5d"/><stop offset=".16" stop-color="#c65a6b"/><stop offset=".48" stop-color="#5d3072"/><stop offset="1" stop-color="#141a3b"/></linearGradient>
<linearGradient id="sun" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff5bd"/><stop offset=".52" stop-color="#ffd166"/><stop offset="1" stop-color="#ff8845"/></linearGradient>
<radialGradient id="glow" cx=".5" cy=".5" r=".5"><stop offset="0" stop-color="#ffb35c" stop-opacity=".6"/><stop offset="1" stop-color="#ffb35c" stop-opacity="0"/></radialGradient>
</defs>
<rect width="900" height="675" fill="url(#sky)"/>
<g fill="#f8e9c8">
<circle cx="92" cy="76" r="2.4"/><circle cx="168" cy="132" r="1.8"/><circle cx="236" cy="64" r="2"/><circle cx="318" cy="112" r="1.6"/><circle cx="386" cy="58" r="2.2"/><circle cx="462" cy="96" r="1.5"/><circle cx="738" cy="72" r="2"/><circle cx="806" cy="136" r="1.7"/><circle cx="852" cy="64" r="2.3"/><circle cx="60" cy="162" r="1.6"/><circle cx="690" cy="188" r="1.5"/><circle cx="558" cy="150" r="1.4"/>
</g>
<circle cx="592" cy="305" r="196" fill="url(#glow)"/>
<circle cx="592" cy="305" r="116" fill="url(#sun)"/>
<g fill="#b74c70" opacity=".78">
<rect x="36" y="216" width="352" height="12" rx="6"/><rect x="98" y="238" width="236" height="9" rx="4.5"/><rect x="0" y="182" width="174" height="8" rx="4"/>
</g>
<g fill="#ffb66d" opacity=".7">
<rect x="472" y="250" width="286" height="11" rx="5.5"/><rect x="560" y="275" width="220" height="8" rx="4"/><rect x="688" y="228" width="156" height="7" rx="3.5"/>
</g>
<g fill="none" stroke="#1b1738" stroke-width="4" stroke-linecap="round">
<path d="M238 154q10-10 20 0M268 136q8-8 16 0M302 162q9-9 18 0M700 150q9-9 18 0M730 164q7-7 14 0"/>
</g>
<path d="M0 436 118 330 208 392 345 262 468 396 590 322 736 420 834 366 900 402V492H0Z" fill="#63326f"/>
<path d="M345 262 386 300 354 316 326 298Z" fill="#8b4784"/>
<path d="M0 474 106 398 212 452 314 374 436 474 562 410 686 478 804 424 900 462V528H0Z" fill="#372154"/>
<rect y="474" width="900" height="201" fill="url(#lake)"/>
<path d="M0 474h900v36l-118-18-118 18-118-20-116 20-118-18-118 20-100-18-92 14Z" fill="#23163e" opacity=".55"/>
<g fill="#ffd67a">
<rect x="528" y="492" width="128" height="9" rx="4.5"/><rect x="552" y="508" width="82" height="8" rx="4"/><rect x="566" y="524" width="54" height="7" rx="3.5"/><rect x="576" y="540" width="34" height="6" rx="3"/><rect x="582" y="556" width="22" height="5" rx="2.5"/>
</g>
<g fill="#ff9a57" opacity=".8"><rect x="486" y="484" width="86" height="5" rx="2.5"/><rect x="622" y="486" width="74" height="5" rx="2.5"/><rect x="504" y="501" width="36" height="5" rx="2.5"/><rect x="646" y="501" width="52" height="5" rx="2.5"/></g>
<g opacity=".38" fill="#21163d"><path d="M90 474h150l-70 74Z"/><path d="M738 474h142l-64 88Z"/><path d="M436 474h130l-62 54Z"/></g>
<path d="M372 514c28 0 48 6 78 2l-8 12c-24 3-44 1-62-2Z" fill="#151832"/>
<rect x="414" y="482" width="3" height="34" fill="#151832"/>
<path d="M417 484l28 22h-28Z" fill="#ffd166"/>
<path d="M418 492c10-4 18-4 28 0l-3 5h-22Z" fill="#f0794d"/>
<path d="M408 525h38l-5 5h-28Z" fill="#ffd166" opacity=".65"/>
<path d="M0 576c92-64 224-68 344-10 34 16 58 48 74 109H0Z" fill="#131832"/>
<path d="M900 560c-118-32-238 0-332 58-28 17-46 38-56 57h388Z" fill="#10152e"/>
<path d="M334 628c74-28 172-22 254 10 20 8 32 22 38 37H280c8-24 24-38 54-47Z" fill="#1d2547"/>
<g fill="#0c1128">
<path d="M86 502 126 610H46Z"/><path d="M92 548 142 640H42Z"/><path d="M164 532 198 628h-68Z"/><path d="M166 574 208 658h-84Z"/><rect x="100" y="612" width="8" height="40"/><rect x="176" y="628" width="7" height="36"/>
<path d="M806 520 762 636h88Z"/><path d="M800 568 750 656h100Z"/><path d="M734 550 698 642h72Z"/><path d="M732 590 688 668h88Z"/><rect x="797" y="644" width="8" height="31"/><rect x="729" y="642" width="7" height="33"/>
</g>
<g fill="#0a0f24">
<path d="M0 636c60-22 124-18 184 12 34 17 56 38 68 27H0Z"/><path d="M900 640c-56-18-120-8-180 22-26 13-42 22-52 13h232Z"/>
</g>
</svg>"##;

pub fn logo_svg() -> String {
    let mut sunburst = String::new();
    for i in 0..16 {
        let deg = i as f32 * 22.5;
        sunburst.push_str(&format!(
            r#"<path transform="rotate({deg})" d="M0 -302 L19 -228 L0 -238 L-19 -228Z"/>"#
        ));
    }
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="900" height="675" viewBox="0 0 900 675">
<rect width="900" height="675" fill="#f3ead7"/>
<g transform="translate(450 330)" fill="#ee6a2c">{sunburst}</g>
<g fill="#173d32">
<path d="M146 148l8 22 22 8-22 8-8 22-8-22-22-8 22-8Z"/><path d="M758 500l6 16 16 6-16 6-6 16-6-16-16-6 16-6Z"/>
</g>
<g fill="#ee6a2c">
<path d="M760 142l9 24 24 9-24 9-9 24-9-24-24-9 24-9Z"/><path d="M138 512l7 18 18 7-18 7-7 18-7-18-18-7 18-7Z"/>
<circle cx="176" cy="318" r="8"/><circle cx="728" cy="332" r="8"/><circle cx="716" cy="384" r="5"/><circle cx="190" cy="388" r="5"/>
</g>
<circle cx="450" cy="330" r="222" fill="#ee6a2c"/>
<circle cx="450" cy="330" r="208" fill="#173d32"/>
<circle cx="450" cy="330" r="192" fill="none" stroke="#f7efd9" stroke-width="3" stroke-linecap="round" stroke-dasharray="1 13"/>
<text x="450" y="244" text-anchor="middle" font-family="Georgia, serif" font-weight="900" font-size="104" letter-spacing="3" fill="#f7efd9">NGOPI</text>
<g fill="none" stroke="#ee6a2c" stroke-width="9" stroke-linecap="round">
<path d="M404 290c-18-17 12-27-2-44"/><path d="M458 290c-18-17 12-27-2-44"/><path d="M512 290c-18-17 12-27-2-44"/>
</g>
<path d="M352 342h152v56c0 36-30 62-76 62s-76-26-76-62Z" fill="#f7efd9"/>
<path d="M360 350h136v24c-18 10-42 14-68 14s-50-4-68-14Z" fill="#6b3a24"/>
<path d="M504 356h28c24 0 38 14 38 32s-16 34-42 34h-24v-18h22c13 0 22-7 22-16s-9-15-22-15h-22Z" fill="#f7efd9"/>
<rect x="332" y="458" width="200" height="16" rx="8" fill="#ee6a2c"/>
<rect x="362" y="466" width="140" height="5" rx="2.5" fill="#173d32" opacity=".25"/>
<text x="450" y="514" text-anchor="middle" font-family="Arial, sans-serif" font-weight="900" font-size="27" letter-spacing="6" fill="#f7efd9">KEDAI KOPI</text>
<text x="450" y="542" text-anchor="middle" font-family="Arial, sans-serif" font-weight="700" font-size="15" letter-spacing="5" fill="#ffb17a">SEJAK 2018</text>
</svg>"##
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleKind {
    Senja,
    Logo,
    Photo,
}

impl SampleKind {
    pub const ALL: &'static [SampleKind] = &[SampleKind::Senja, SampleKind::Logo, SampleKind::Photo];

    pub fn title(self) -> &'static str {
        match self {
            SampleKind::Senja => "Senja di Bukit",
            SampleKind::Logo => "Ngopi Dulu",
            SampleKind::Photo => "Ladang Poppies",
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            SampleKind::Senja => "Ilustrasi senja bergaya poster",
            SampleKind::Logo => "Badge kedai kopi retro",
            SampleKind::Photo => "Foto bunga poppies",
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            SampleKind::Senja => "Ilustrasi",
            SampleKind::Logo => "Logo",
            SampleKind::Photo => "Foto",
        }
    }

    pub fn filename(self) -> &'static str {
        match self {
            SampleKind::Senja => "senja-di-bukit.svg",
            SampleKind::Logo => "ngopi-dulu.svg",
            SampleKind::Photo => "ladang-poppies.jpg",
        }
    }

    pub fn export_base(self) -> &'static str {
        match self {
            SampleKind::Senja => "senja-di-bukit",
            SampleKind::Logo => "ngopi-dulu",
            SampleKind::Photo => "ladang-poppies",
        }
    }

    pub fn preset(self) -> Preset {
        match self {
            SampleKind::Senja => Preset::Ilustrasi,
            SampleKind::Logo => Preset::Logo,
            SampleKind::Photo => Preset::Photo,
        }
    }

    pub fn is_svg(self) -> bool {
        !matches!(self, SampleKind::Photo)
    }

    pub fn bytes(self) -> Vec<u8> {
        match self {
            SampleKind::Senja => SENJA_SVG.as_bytes().to_vec(),
            SampleKind::Logo => logo_svg().into_bytes(),
            SampleKind::Photo => PHOTO_JPG.to_vec(),
        }
    }
}
