"""Predeclared model IDs for final public-prior comparison."""
CASES=[]
for source,label in [('dp2_b_960_w8','Depth Pro 2 B 960 8장'),('dp2_l_960_w8','Depth Pro 2 L 960 8장'),('dp2_b_960_w1','Depth Pro 2 B 960 단일 사진'),('dp2_h_960_w4','Depth Pro 2 H 960 4장'),('dp2_b_1440_w4','Depth Pro 2 B 원본 1440 4장')]:
 for mode,setting,title in [('raw','strict','예측 크기와 엄격한 융합'),('anchor','strict','RGB anchor와 엄격한 융합'),('anchor','loose','RGB anchor와 완화한 융합')]:CASES.append((source+'_'+mode+'_'+setting,label+' '+title))
 if source in ['dp2_b_960_w8','dp2_l_960_w8','dp2_h_960_w4']:CASES.append((source+'_anchor_loose_graft',label+' 기존 C26에 면 추가'))
for kind,label in [('nir','NIR 원본'),('rgbnir','RGB와 NIR 원본'),('nir_clahe','NIR 대비 보정'),('rgbnir_clahe','RGB와 NIR 대비 보정')]:
 for support in [1,2]:CASES.append((f'{kind}_graph_s{support}',label+f' graph cut 지지 {support}'))
for source,trim,label in [('rgb','supported','RGB 점과 Poisson 대조군'),('dp2_l_960_w8_anchor_loose','supported','RGB와 learned prior Poisson 근거 제한'),('dp2_l_960_w8_anchor_loose','permissive','RGB와 learned prior Poisson 넓은 추정')]:CASES.append(('poisson_'+source+'_'+trim,label))
for source,label in [('dp2_b_960_w8_anchor_loose_graft','Depth Pro 2 B'),('dp2_l_960_w8_anchor_loose_graft','Depth Pro 2 L'),('dp2_h_960_w4_anchor_loose_graft','Depth Pro 2 H')]:CASES.append((source+'_free_space',label+' RGB free space 검증 후 면 보완'))
for source,label in [('dp2_l_960_w8_anchor_strict','L 엄격 depth'),('dp2_l_960_w8_anchor_loose','L 완화 depth')]:
 for joint in [False,True]:CASES.append((source+('_jointgraph' if joint else '_graphcut'),label+(' RGB 점 통합 graph cut' if joint else ' graph cut')))
CASES=[(f'D{i:02d}',n,t) for i,(n,t) in enumerate(CASES,1)]
