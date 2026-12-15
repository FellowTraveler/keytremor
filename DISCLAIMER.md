# Disclaimer and acceptable use

This file adds context to the [LICENSE](LICENSE). It does not replace it and it is not legal advice.

## Purpose

keytremor is a non-commercial security research and education project. It reproduces a side channel that
was already public (BRUTUS, arXiv:2609.21569) so that the risk can be measured and defenses can be built and
tested in the open. It ships defensive tools (`whoreads`, `shield`, `leakcheck`) next to the measurement
code. See [docs/disclosure.md](docs/disclosure.md).

It is published for security researchers, platform vendors, educators and people who want to check their
own machine. It is not designed, intended or supported as a tool to monitor anyone.

## Acceptable use

You may only use keytremor:

- on your own typing, or on the typing of people who gave you their informed, explicit consent beforehand;
- on hardware you own, or that you are explicitly authorized to test;
- in compliance with every law that applies to you.

You must not use keytremor, or anything derived from it, to capture, infer or record what another person
types without their consent, to get around a security measure, or to access a system or data without
authorization. In most countries this is a criminal offence (for example under the national laws that
implement EU Directive 2013/40/EU and the Council of Europe Convention on Cybercrime, or the US Computer
Fraud and Abuse Act) and it may also breach data protection law such as the GDPR.

The project does not include, and will not accept contributions that add: hiding from the user, persistence,
remote collection or upload of recordings, or pre-trained models meant to read a person who did not train
them.

## Your responsibility

You alone decide how you use this software and you alone are responsible for it. The authors and
contributors do not control how it is used, do not endorse unlawful use, and accept no responsibility for
what anyone does with it.

## No warranty, limitation of liability

The software is provided "as is", free of charge, without warranty of any kind, as stated in the
[LICENSE](LICENSE). To the fullest extent permitted by the law that applies, the authors and contributors
are not liable for any claim, damage or loss arising from the software or from its use, including loss of
data, exposure of recorded keystrokes, hardware wear or damage, or legal consequences of misuse. Nothing
here excludes liability that cannot be excluded under that law.

## Hardware and system risks

- The Swift helpers use undocumented macOS interfaces (the SPU HID sensor devices and the private
  `MultitouchSupport` framework). They may stop working, or behave differently, on any macOS update.
- `keytremor shield` drives the trackpad's haptic motor well outside its normal use. Strength and duty cycle
  are capped in software, but long-term effects on the hardware are unknown. You run it at your own risk.
- `record`, `play` and `leakcheck --keep` store what you type, in clear text, on your disk
  (see [Privacy](README.md#privacy)). Protecting and deleting those files is up to you.

## Data

keytremor has no telemetry and uploads nothing. The authors receive, store and process no data from users
of the software. Do not send recordings, `keys.csv` files or other personal data in issues or pull requests.

## Not a product, no support

keytremor is research code shared for free, outside any commercial activity. It is not a product placed on
the market, it comes with no support, no maintenance commitment and no guarantee of security updates.

## Trademarks and affiliation

Apple, Mac, MacBook, MacBook Air, macOS and Apple Silicon are trademarks of Apple Inc. They are used here
only to describe the hardware and software that were tested. keytremor is an independent project. It is not
affiliated with, sponsored by or endorsed by Apple Inc., nor by the authors of the BRUTUS paper.

## Results

The numbers in this repository come from one typist on one laptop under the conditions described in the
README and reports. They are research measurements with no guarantee of accuracy or fitness for any purpose.
