import inspect
import numpy as np
import pandas as pd
import torch
from src import text_eval, mimic_cohort
from src.deep_models import RFVVocab, PAD
from src.text_models import TextTriageNet, build_text_table, text_indices
from src.mimic_multimodal import FusionNet


def fake_encode(texts):
    return np.array([[len(t), t.count('a'), 1.0] for t in texts], dtype=np.float32)


def test_text_table_gives_unseen_codes_a_vector():
    index, table = build_text_table([15250, 10501], {15250: 'Nausea', 10501: 'Chest pain'}, fake_encode)
    rows = text_indices(np.array([[10501, 0, 99999]]), index)
    assert rows[0, 0] == index[10501] and rows[0, 1] == PAD and rows[0, 2] == 1
    assert np.abs(table[index[10501]]).sum() > 0 and (table[:2] == 0).all()


def test_text_net_runs_without_learned_code_embeddings():
    torch.manual_seed(0)
    codes = np.array([[15250, 10501, 0, 0, 0]] * 4)
    vocab = RFVVocab().fit(codes)
    index, table = build_text_table([15250, 10501], {15250: 'Nausea', 10501: 'Chest pain'}, fake_encode)
    rfv = np.concatenate([vocab.transform(codes), text_indices(codes, index)[..., None]], axis=-1)
    for mode in ('text', 'text+hier'):
        net = TextTriageNet(3, vocab.sizes(), table, emb_dim=4, mode=mode)
        logp = net(torch.randn(4, 3), torch.tensor(rfv))
        assert torch.allclose(logp.exp().sum(1), torch.ones(4), atol=1e-5)
    assert len(TextTriageNet(3, vocab.sizes(), table, emb_dim=4, mode='text').emb) == 0


def test_text_eval_never_reads_test_year():
    assert '2022' not in inspect.getsource(text_eval)


def test_mimic_labels_align_with_nhamcs_classes():
    stays = pd.DataFrame({'hadm_id': [np.nan, 1.0, 2.0, np.nan, np.nan],
                          'disposition': ['HOME', 'ADMITTED', 'ADMITTED', 'TRANSFER', 'ELOPED'],
                          'outtime': ['2150-01-01 10:00'] * 5})
    transfers = pd.DataFrame({'hadm_id': [1, 1, 2, 2], 'eventtype': ['ED', 'admit', 'ED', 'admit'],
                              'careunit': ['Emergency Department', 'Medical Intensive Care Unit (MICU)',
                                           'Emergency Department', 'Medicine'],
                              'intime': ['2150-01-01 08:00', '2150-01-01 10:00', '2150-01-01 08:00', '2150-01-01 11:00']})
    icustays = pd.DataFrame({'hadm_id': [1], 'intime': ['2150-01-01 10:00']})
    lab = mimic_cohort.label_stays(stays, transfers, icustays)
    assert lab.label.tolist() == [0, 1, 2, 3, -1]
    assert lab.icu_within_24h.tolist() == [False, True, False, False, False]


def test_mimic_split_is_patient_level_and_features_exclude_post_triage_columns():
    assert len({mimic_cohort.subject_split(10000032) for _ in range(3)}) == 1
    feature_cols = set(mimic_cohort.NUMERIC + mimic_cohort.CATEGORICAL + [mimic_cohort.TEXT])
    assert not feature_cols & mimic_cohort.FORBIDDEN


def test_fusion_net_shapes():
    net = FusionNet(5, 8)
    logp = net(torch.randn(3, 5), torch.randn(3, 8))
    assert logp.shape == (3, 4) and torch.allclose(logp.exp().sum(1), torch.ones(3), atol=1e-5)


def test_prior_counts_use_only_events_before_arrival():
    out = mimic_cohort.prior_counts(np.array([1, 1, 2]), pd.Series(['2150-01-31', '2150-06-01', '2150-01-31']),
                                    np.array([1, 1, 1, 2]),
                                    pd.Series(['2150-01-01', '2150-01-31', '2150-05-20', '2150-02-01']))
    assert out[30].tolist() == [1, 1, 0]     # same-time event and later events are not counted
    assert out[365].tolist() == [1, 3, 0]


def test_pain_status_keeps_non_reportable_signal():
    s = mimic_cohort.pain_status(pd.Series(['7', 'unable', None, '13', 'UA']))
    assert s.tolist() == ['numeric', 'not_reportable', 'missing', 'out_of_range', 'not_reportable']


def test_charlson_codes_map_icd9_and_icd10():
    from src import comorbidity
    f = comorbidity.flag_codes(['4280', 'I509', 'E119', 'E1122', '1970', 'C787', 'K7030', 'V420', '2500'],
                               [9, 10, 10, 10, 9, 10, 10, 9, 10])
    assert f.chf.tolist()[:2] == [True, True]
    assert f.diabetes[2] and f.diabetes_complicated[3] and not f.diabetes[3]
    assert f.metastatic[4] and f.metastatic[5] and f.mild_liver[6] and f.renal[7]
    assert not f.iloc[8].any()                       # ICD-9 code '2500' read as ICD-10 matches nothing


def test_prior_comorbidity_uses_only_admissions_discharged_before_arrival():
    from src import comorbidity
    adm = pd.DataFrame({'subject_id': [1, 1, 1], 'hadm_id': [10, 11, 12],
                        'dischtime': ['2140-01-01 00:00', '2150-01-01 09:00', '2150-01-02 00:00']})
    dx = pd.DataFrame({'hadm_id': [10, 11, 11, 12], 'icd_code': ['4280', 'I509', 'C787', 'B20'],
                       'icd_version': [9, 10, 10, 10]})
    out = comorbidity.prior_comorbidity(np.array([1, 2]), ['2150-01-01 10:00', '2150-01-01 00:00'], adm, dx)
    # hadm 10 is > 5 years old, hadm 12 is discharged after arrival: only hadm 11 counts
    assert out.loc[0, 'cci_chf'] == 1 and out.loc[0, 'cci_metastatic'] == 1 and out.loc[0, 'cci_hiv'] == 0
    assert out.loc[0, 'cci_score'] == 7 and out.loc[0, 'n_hosp_5y_discharged'] == 1
    assert out.loc[1].sum() == 0


def test_temporal_split_uses_anchor_year_group():
    yr = mimic_cohort.approx_year([2150, 2152], [2150, 2150], ['2014 - 2016', '2014 - 2016'])
    assert yr.tolist() == [2015, 2017]
    assert mimic_cohort.temporal_split([2015, 2017, 2018]).tolist() == ['train', 'validation', 'test']


def _mcmed_visits():
    return pd.DataFrame({'MRN': [1, 1, 2, 3], 'CSN': [11, 12, 21, 31], 'Age': [70, 70, 30, 45], 'Gender': ['F', 'F', 'M', 'U'],
                         'Means_of_arrival': ['Ambulance', 'Car', None, 'Police'],
                         'Triage_Temp': [37.0, 39.0, 36.5, 37.2], 'Triage_HR': [90, 120, 70, 80], 'Triage_RR': [16, 24, 14, 18],
                         'Triage_SpO2': [97, 88, 99, 98], 'Triage_SBP': [130, 90, 120, 125], 'Triage_DBP': [80, 50, 70, 75],
                         'Triage_acuity': ['3-Urgent', '1-Resuscitation', 'Unknown', '4-Semi-Urgent'],
                         'CC': ['CHEST PAIN', 'SHORTNESS OF BREATH', 'ANKLE INJURY', 'COUGH'],
                         'ED_dispo': ['Observation', 'ICU', 'Discharge', 'Inpatient'],
                         'Arrival_time': ['2200-01-01T10:00:00Z', '2200-03-01T10:00:00Z', '2200-01-01T10:00:00Z', '2200-01-05T10:00:00Z']})


def test_mcmed_labels_units_and_history():
    from src import mcmed_cohort
    pmh = pd.DataFrame({'MRN': [1, 1], 'Noted_date': ['2199-06-01', '2200-03-01'], 'CodeType': ['Dx10', 'Dx10'],
                        'Code': ['I50.9', 'C78.7']})
    kept, audit = mcmed_cohort.build(_mcmed_visits(), pmh)
    assert kept.label.tolist() == [2, 1, 0, 2]                       # observation -> inpatient by default
    assert abs(kept.temperature[0] - 98.6) < 0.01 and kept.acuity.isna()[2] and kept.acuity[1] == 1
    assert kept.arrival_transport.tolist() == ['AMBULANCE', 'WALK IN', 'UNKNOWN', 'OTHER']
    assert kept.n_ed_90d.tolist() == [0, 1, 0, 0] and kept.n_hosp_90d[1] == 1    # earlier observation stay counted
    assert kept.cci_chf[1] == 1 and kept.cci_metastatic[1] == 0     # same-day problem-list entry not used
    assert (kept.pain_status == 'missing').all()
    assert mcmed_cohort.build(_mcmed_visits(), observation='exclude')[0].label.tolist() == [1, 0, 2]


def test_external_validation_drops_fields_defined_differently_across_sites():
    from src.mimic_multimodal import feature_columns
    num, cat = feature_columns(external=True)
    assert 'pain' not in num and 'pain_status' not in cat and not any(c.startswith(('n_', 'cci_')) for c in num)
    assert {'acuity', 'arrival_transport'} <= set(cat) and 'heartrate' in num
