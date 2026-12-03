"""Exact source-hash aliases for the verified 2026-11-19 project rename.

Used only when comparing saved requests. New records keep actual current source
hashes; old payloads/provenance are never changed. Unknown hashes are not aliases.
"""

RENAME_SOURCE_HASHES = {'d3b9083258c91e791c07d6267b60c04dc32022cb7989dede4f14c1a698853b91': 'f054d19e7fc422a2b2ab749e76d1a6617d869806ab0f3ebf18d6c667d44cf4e8', '2098e9f82c337db55e5da1d2d182e381445010832b87adc17f82d8da8910e79b': '697825bd8a15045804c00d89b1910af2797c48193c28d4e54d317c4fd908ffcc', '0fe830ee24292774ff29d866d81f503cfd406311fa176b487b20d021a613c414': '521b30c6d36550566387131cedd59ee59ed71c3db8345d0a2eb57a0d42bbfcbd', '3dce6d9f2cfcfc013a0835f065a3f7f2d315ddf1af9258fd267640e9f2e3706f': '11b20699b85f0a016ae2a34a3c64d51ce7206efde91341b661fc705b63383339', '870617dfea0092771fdd3f0c0e693ce5aebb679caf8ba79bc49ec447b57ba13d': '2f74682e63caeed08893ef5165218e669a388dbf6dc4af283040bf3e668baa75', '60b4662873fce453c64c1132a9355a9e30799c0f8968d87abcc2e501f79e4ca2': 'acd24cdc7fb928047716bd27ef2c4cdb1c3c56971f1bc84980d0145d5de98707'}


def canonical_source_hashes(value):
    if isinstance(value, dict):
        return {key: canonical_source_hashes(item) for key, item in value.items()}
    if isinstance(value, list):
        return [canonical_source_hashes(item) for item in value]
    if isinstance(value, str):
        return RENAME_SOURCE_HASHES.get(value, value)
    return value
