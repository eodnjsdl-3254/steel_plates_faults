import csv, io, zipfile, itertools
from pathlib import Path
from collections import Counter
from xml.etree import ElementTree as ET
root=Path(__file__).resolve().parents[1]
def read(name):
    with (root/'data'/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
p=read('results/tableau_stf_holdout_07_verify.csv')
r=read('steel_plates_faults.csv')
ref=read('results/final_07_champion_comparison.csv')
models=sorted(set(x['Model'] for x in p))
grades=['상','중','하']
counts=Counter()
for x in r:
    fault,=[k for k in list(x)[-7:] if int(x[k])]
    counts['A300' if int(x['TypeOfSteel_A300']) else 'A400',fault]+=1
assert len(r)==1941 and counts['A300','K_Scatch']==counts['A300','Stains']==1
report=['# STF 07 · FE_27 교차 검증','','CSV 재집계 결과 (Tableau 화면 검증 별도). 모델별 고유 ID 389개. 기준표의 1·3·4·6번 순서.','','|모델|7종 정확도|3등급 정확도|상→하|평균 벌점|90% 초과 오답|','|---|---:|---:|---:|---:|---:|']
buf=io.StringIO(newline='')
out=csv.writer(buf)
fields=['Model','Steel_Type','Panel','Category','Metric','Value']
out.writerow(fields)
assert len(models)==4
for m,i in zip(models,[0,2,3,5]):
    rows=[x for x in p if x['Model']==m]
    assert len(rows)==len(set(x['Row_ID'] for x in rows))==389
    for s in ['전체','A300','A400']:
        a=[x for x in rows if s=='전체' or x['Steel_Type']==s]
        n=len(a)
        mat=Counter((x['Actual_Grade'],x['Pred_Grade']) for x in a)
        v=[sum(x['Actual']==x['Predicted'] for x in a)/n,sum(mat[g,g] for g in grades)/n,mat['상','하'],sum(float(x['Penalty']) for x in a)/n,sum(float(x['Max_Proba'])>.9 and x['Actual']!=x['Predicted'] for x in a)]
        if s=='전체':
            for val,k in zip(v,['7Cls_Acc','3Grade_Acc','Leak_5pt','Mean_Penalty','Over90_Wrong']):
                if abs(val-float(ref[i][k]))>1e-9: print('DIFF',m,k,val,ref[i][k],sum(int(x['Is_Over90_Wrong']) for x in a))
            report.append(f'|{m}|{v[0]:.4f}|{v[1]:.4f}|{v[2]}|{v[3]:.4f}|{v[4]}|')
            print(m,v,mat)
        for k,val in zip(['1  7종 정확도','2  등급 정확도','3  상→하','4  평균 벌점','5  고확신 오답'],v):
            out.writerow([m.split(' (')[0],s,'KPI',m,k,round(val,4)])
        for g,h in itertools.product(grades,repeat=2):
            out.writerow([m.split(' (')[0],s,'Matrix',g,h,mat[g,h]])
        for (steel,f),c in counts.items():
            if s in ['전체',steel]:
                out.writerow([m.split(' (')[0],s,'Fault',steel,f,c])
print(counts)

raw={x['row_id']:x for x in read('results/final_07_holdout_predictions.csv')}
assert all(abs(float(x['Max_Proba'])-float(raw[x['Row_ID']]['Max_Proba_Raw']))<1e-6 for x in p if x['Model']==models[0])
report+=['','20개 중 19개 일치. Basic의 고확신 오답은 검증 CSV 17건, 기준표 52건이다. Basic의 Max_Proba는 SoftVote Raw와 소수점 6자리 정밀도에서 같다. final_07_holdout_predictions.csv에 Basic 전용 확률이 없어 52건을 독립 검증할 수 없다. 통합 문서에는 CSV 집계값을 표시한다.','','Adv Safe 혼동행렬 (실제 행, 예측 열)','','|실제 / 예측|상|중|하|','|---|---:|---:|---:|']
safe=Counter((x['Actual_Grade'],x['Pred_Grade']) for x in p if x['Model']==models[-1])
for g in grades:
    report.append('|'+g+'|'+'|'.join(str(safe[g,h]) for h in grades)+'|')
report+=['','원본 1,941건 중 A300의 K_Scatch와 Stains는 각각 1건. 강종별 건수는 모델 선택과 무관하다.','','저장소 루트에서 python docs/build_tableau.py 실행 시 CSV를 재집계하고 패키지를 갱신한다.']
dest=root/'docs'
(dest/'STF_07_recomputed.md').write_text('\n'.join(report),encoding='utf8')
names=['01  모델 비교  ·  Basic 고확신 오답은 검증 보류','02  등급 판정  ·  실제 행 × 예측 열','03  강종별 결함 건수  ·  원본 1941건']
xml="""<workbook source-build="0.0.0 (0000.0.0.0)" version="18.1" source-platform="win" xmlns:user="http://www.tableausoftware.com/xml/user"><datasources>
<datasource hasconnection="false" inline="true" name="Parameters" version="18.1">"""
for key,values in [('Model',['전체']+[m.split(' (')[0] for m in models]),('Steel_Type',['전체','A300','A400'])]:
    xml+=f"""<column datatype="string" name="[{key}]" param-domain-type="list" role="measure" type="nominal" value="&quot;전체&quot;"><calculation class="tableau" formula="&quot;전체&quot;"/><members>"""
    xml+=''.join(f'<member value="&quot;{v}&quot;"/>' for v in values)+'</members></column>'
xml+='''</datasource><datasource inline="true" name="STF" version="18.1">
<connection class="textscan" directory="Data" filename="STF.csv" password="" server="">
<relation name="STF.csv" table="[STF#csv]" type="table"><columns character-set="utf-8" header="yes" locale="en_US" separator=",">'''
for j,k in enumerate(fields):
    xml+=f'<column datatype="{"real" if j==5 else "string"}" name="{k}" ordinal="{j}"/>'
xml+='</columns></relation></connection>'
cols=''.join(f'<column datatype="string" name="[{k}]" role="dimension" type="nominal"/>' for k in fields[:-1])
cols+='<column default-format="n0" datatype="real" name="[Value]" role="measure" type="quantitative"/>'
cols+="""<column datatype="boolean" name="[Selected]" role="dimension" type="nominal"><calculation class="tableau" formula="[Steel_Type]=[Parameters].[Steel_Type] AND ([Parameters].[Model]='전체' OR [Model]=[Parameters].[Model])"/></column>"""
xml+=cols+'</datasource></datasources><worksheets>'
for name,panel,dims in zip(names,['KPI','Matrix','Fault'],[['Model'],['Model','Category'],['Category']]):
    xml+=f'<worksheet name="{name}"><table><view><datasources><datasource name="STF"/><datasource name="Parameters"/></datasources><datasource-dependencies datasource="STF">'+cols
    for k in fields[:-1]+['Selected']:
        xml+=f'<column-instance column="[{k}]" derivation="None" name="[none:{k}:nk]" pivot="key" type="nominal"/>'
    xml+='<column-instance column="[Value]" derivation="Max" name="[max:Value:qk]" pivot="key" type="quantitative"/></datasource-dependencies>'
    for k,v in [('Panel','&quot;'+panel+'&quot;'),('Selected','true')]:
        xml+=f'<filter class="categorical" column="[STF].[none:{k}:nk]"><groupfilter function="member" level="[none:{k}:nk]" member="{v}"/></filter>'
    xml+='''<aggregation value="true"/></view><style/><panes><pane><view><breakdown value="auto"/></view><mark class="Square"/><encodings><color column="[STF].[max:Value:qk]"/><text column="[STF].[max:Value:qk]"/></encodings><style><style-rule element="mark"><format attr="mark-labels-show" value="true"/></style-rule></style></pane></panes><rows>('''+' / '.join('[STF].[none:'+k+':nk]' for k in dims)+')</rows><cols>[STF].[none:Metric:nk]</cols></table></worksheet>'
xml+='''</worksheets><dashboards><dashboard name="STF 07"><style/><size maxheight="710" maxwidth="1040" minheight="710" minwidth="1040"/><datasources><datasource name="STF"/><datasource name="Parameters"/></datasources><zones><zone h="100000" id="6" type="layout-basic" w="100000" x="0" y="0">'''
for j,k in enumerate(['Model','Steel_Type']):
    xml+=f'<zone h="8000" id="{j+4}" param="[Parameters].[{k}]" type="paramctrl" w="50000" x="{50000*j}" y="0"/>'
for j,(y,h) in enumerate([(8000,23000),(31000,47000),(78000,22000)]):
    xml+=f'<zone h="{h}" id="{j+1}" name="{names[j]}" show-title="true" w="100000" x="0" y="{y}"/>'
xml+='</zone></zones></dashboard></dashboards><windows>'
for name in names:
    xml+=f'<window class="worksheet" name="{name}"><cards/><viewpoint><zoom type="entire-view"/></viewpoint></window>'
xml+='<window class="dashboard" name="STF 07"><viewpoints>'+''.join(f'<viewpoint name="{name}"><zoom type="entire-view"/></viewpoint>' for name in names)+'</viewpoints><active id="-1"/></window></windows></workbook>'
params=xml.split('version="18.1">',1)[1].split('</datasource>')[0]
xml=xml.replace('</datasources><datasource-dependencies','</datasources><datasource-dependencies datasource="Parameters">'+params+'</datasource-dependencies><datasource-dependencies').replace('</datasources><zones>','</datasources><datasource-dependencies datasource="Parameters">'+params+'</datasource-dependencies><zones>')
xml=xml.replace('<mark class="Square"/><encodings><color column="[STF].[max:Value:qk]"/>','<mark class="Text"/><encodings>',1).replace('<window class="dashboard"','<window maximized="true" class="dashboard"')
xml=xml.replace('default-format="n0"','default-format="n0"',2).replace('<style/><panes>', '<style><style-rule element="cell"><format attr="text-format" field="[STF].[max:Value:qk]" value="n0.0000"/></style-rule></style><panes>',1)
ET.fromstring(xml)
with zipfile.ZipFile(dest/'STF_07.twbx','w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('STF_07.twb',xml)
    z.writestr('Data/STF.csv',buf.getvalue().encode('utf-8-sig'))

