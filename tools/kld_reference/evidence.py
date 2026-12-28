# SPDX-License-Identifier: Apache-2.0
"""Verify producer evidence, independently of disposable CPU controls."""
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .schema import canonical, digest, keys, require, sha

EXPECTED = dict(scale='scale changed the logit distribution', expert='selected expert changed',
                position='position ID changed', image_span='image span missing', byte='reference SHA-256 mismatch')


def verify_signature(public, receipt):
    body = receipt.copy()
    signature = bytes.fromhex(digest(body.pop('signature'), 128))
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(digest(public))).verify(signature, canonical(body))
    except InvalidSignature as exc:
        raise ValueError('Invalid receipt signature') from exc
    return body


def verify_fault_receipt(public, receipt, manifest):
    # A successful synthetic self-test says nothing about an upstream freeze.
    family = manifest['family']
    files = manifest['files']
    expected = dict(schema=1, implementation='upstream', family=family, corpus_id=manifest['corpus_id'],
                    source_sha256=sha(canonical(manifest['source'])),
                    producer_sha256=files['controls/producer.json']['sha256'],
                    reference_sha256=files['full/reference.kld']['sha256'])
    keys(receipt, (*expected, 'failures', 'signature'))
    body = verify_signature(public, receipt)
    failures = body.pop('failures')
    require(canonical(body) == canonical(expected), 'Wrong upstream fault receipt identity')
    reasons = EXPECTED.copy()
    if family == 'inkling2':
        reasons.pop('image_span')
    if family == 'muse_glimmer':
        reasons.pop('expert')
    keys(failures, reasons)
    seen = {expected['reference_sha256']}
    for name, reason in reasons.items():
        item = keys(failures[name], ('mutant_sha256', 'observed'))
        mutant = digest(item['mutant_sha256'])
        require(item['observed'] == reason and mutant not in seen, 'Invalid upstream negative control')
        seen.add(mutant)
