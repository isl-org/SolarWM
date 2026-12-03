"""All LTX-2.3 attention call shapes (diffusers/LTX-2.3-Diffusers, 121 frames, 126 audio tokens, 1024 text tokens).
(site, Sq, Skv, heads, head_dim) per resolution; every site runs at B=2 (CFG pass) and B=1 (STG / modality passes)."""
RES = {"768x512": 6144, "1216x704": 13376, "1920x1088": 32640}
A, T = 126, 1024


def shapes():
    out = []
    for res, sv in RES.items():
        for site, sq, skv, d in (("attn1 video self", sv, sv, 128), ("attn2 text cross", sv, T, 128),
                                 ("audio_attn1", A, A, 64), ("audio_attn2", A, T, 64),
                                 ("audio_to_video", sv, A, 64), ("video_to_audio", A, sv, 64)):
            if res != "768x512" and site.startswith("audio_attn"):
                continue        # independent of resolution
            for b in (2, 1):
                out.append(dict(res=res if "video" in site or site.startswith("attn") else "any", site=site,
                                b=b, sq=sq, skv=skv, h=32, d=d))
    return out
