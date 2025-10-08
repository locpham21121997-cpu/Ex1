import streamlit as st
import pandas as pd
import numpy as np
from google import genai
from google.genai.errors import APIError
import io
# Import thư viện để chuyển đổi Word sang Text
try:
    import docx2txt
except ImportError:
    st.error("Lỗi: Vui lòng cài đặt thư viện 'docx2txt' bằng lệnh: pip install docx2txt")
    
# --- Cấu hình Trang Streamlit ---
st.set_page_config(
    page_title="App Đánh giá Phương án Kinh doanh",
    layout="wide"
)

st.title("Ứng dụng Phân Tích Phương án Kinh doanh 🚀")
st.markdown("Sử dụng AI để trích xuất dữ liệu, xây dựng dòng tiền và đánh giá hiệu quả dự án từ file Word.")

# --- Thiết lập API Key ---
try:
    # Lấy API Key từ Streamlit Secrets
    GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY")
    if not GEMINI_API_KEY:
         st.warning("Vui lòng cấu hình Khóa 'GEMINI_API_KEY' trong Streamlit Secrets để sử dụng AI.")
except KeyError:
    st.error("Lỗi cấu hình: Không tìm thấy 'GEMINI_API_KEY' trong Streamlit Secrets.")
    GEMINI_API_KEY = None
    
# Khởi tạo Client
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
MODEL_NAME = 'gemini-2.5-flash'

# --- Hàm AI - Lọc Dữ liệu (Yêu cầu 1) ---
@st.cache_data(show_spinner="Đang trích xuất dữ liệu dự án bằng AI...")
def extract_project_data(file_content, filename):
    """Sử dụng Gemini để trích xuất các thông tin tài chính quan trọng từ nội dung file Word."""
    if not client:
        return {"error": "Thiếu Khóa API."}
        
    try:
        # 1. Chuyển đổi DOCX sang TEXT để dễ dàng cho AI xử lý cấu trúc
        text_content = docx2txt.process(io.BytesIO(file_content))
        
        # 2. Xây dựng Prompt để yêu cầu AI trích xuất dữ liệu
        prompt = f"""
        Bạn là một chuyên gia tài chính. Hãy trích xuất các thông số sau từ nội dung văn bản Phương án Kinh doanh/Dự án Đầu tư được cung cấp.
        Kết quả phải là một **chuỗi JSON duy nhất và hợp lệ** với định dạng như sau:
        {{
            "vốn_đầu_tư": <giá trị số, ví dụ: 5000000000>,
            "dòng_đời_dự_án": <giá trị số năm, ví dụ: 5>,
            "doanh_thu_năm_1": <giá trị số năm đầu tiên, ví dụ: 1000000000>,
            "doanh_thu_tăng_trưởng": <tốc độ tăng trưởng hàng năm dạng thập phân, ví dụ: 0.05 (tức 5%)>,
            "chi_phí_hoạt_động_năm_1": <giá trị số năm đầu tiên, ví dụ: 400000000>,
            "chi_phí_tăng_trưởng": <tốc độ tăng trưởng hàng năm dạng thập phân, ví dụ: 0.02 (tức 2%)>,
            "wacc": <tỷ lệ chiết khấu WACC dạng thập phân, ví dụ: 0.10 (tức 10%)>,
            "thuế_suất": <thuế suất thuế TNDN dạng thập phân, ví dụ: 0.20 (tức 20%)>
        }}

        Nếu không tìm thấy thông số nào, hãy đặt giá trị là 0.0.
        
        Nội dung Phương án Kinh doanh:
        ---
        {text_content[:20000]} 
        ---
        """
        
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=genai.types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )
        
        import json
        return json.loads(response.text)

    except APIError as e:
        return {"error": f"Lỗi gọi Gemini API: {e}"}
    except json.JSONDecodeError:
        return {"error": "AI trả về chuỗi JSON không hợp lệ. Vui lòng thử lại hoặc điều chỉnh file Word."}
    except Exception as e:
        return {"error": f"Lỗi không xác định khi trích xuất dữ liệu: {e}"}

# --- Hàm Tính toán & Xây dựng Dòng tiền (Yêu cầu 2, 3) ---
@st.cache_data
def calculate_project_metrics(data):
    """Xây dựng bảng dòng tiền và tính toán các chỉ số NPV, IRR, PP, DPP."""
    
    # 1. Trích xuất thông số
    I = data.get("vốn_đầu_tư", 0)
    T = int(data.get("dòng_đời_dự_án", 0))
    R_rev = data.get("doanh_thu_năm_1", 0)
    G_rev = data.get("doanh_thu_tăng_trưởng", 0)
    R_opx = data.get("chi_phí_hoạt_động_năm_1", 0)
    G_opx = data.get("chi_phí_tăng_trưởng", 0)
    WACC = data.get("wacc", 0)
    Tax = data.get("thuế_suất", 0)
    
    if T <= 0 or WACC <= 0:
        return None, {"NPV": "N/A", "IRR": "N/A", "PP": "N/A", "DPP": "N/A"}

    # 2. Xây dựng Bảng Dòng tiền (Cash Flow)
    years = np.arange(0, T + 1)
    df_cf = pd.DataFrame(index=years)
    df_cf.index.name = "Năm"
    
    # Khởi tạo
    df_cf['Vốn Đầu Tư (I)'] = [(-I) if year == 0 else 0 for year in years]
    df_cf['Doanh Thu (R)'] = [0] + [R_rev * (1 + G_rev)**(year - 1) for year in years[1:]]
    df_cf['Chi Phí (OPX)'] = [0] + [R_opx * (1 + G_opx)**(year - 1) for year in years[1:]]
    
    # Lợi nhuận trước thuế (EBT)
    df_cf['Lợi Nhuận Trước Thuế (EBT)'] = df_cf['Doanh Thu (R)'] - df_cf['Chi Phí (OPX)']
    
    # Thuế TNDN (Tax)
    df_cf['Thuế (Tax)'] = df_cf['Lợi Nhuận Trước Thuế (EBT)'].apply(lambda x: x * Tax if x > 0 else 0)
    
    # Dòng tiền thuần từ hoạt động (OCF) = EBT - Tax
    df_cf['Dòng Tiền Thuần (OCF)'] = df_cf['Lợi Nhuận Trước Thuế (EBT)'] - df_cf['Thuế (Tax)']
    
    # Dòng tiền thuần của dự án (FCF)
    df_cf['Dòng Tiền (FCF)'] = df_cf['Vốn Đầu Tư (I)'] + df_cf['Dòng Tiền Thuần (OCF)']

    # 3. Tính toán các chỉ số
    cf_values = df_cf['Dòng Tiền (FCF)'].values
    
    # **NPV (Giá trị hiện tại ròng)**
    npv = np.npv(WACC, cf_values)

    # **IRR (Tỷ suất sinh lời nội bộ)**
    try:
        irr = np.irr(cf_values)
    except:
        irr = np.nan
        
    # **PP (Thời gian hoàn vốn)**
    # Tìm năm mà tổng FCF tích lũy chuyển từ âm sang dương
    cumulative_cf = np.cumsum(cf_values)
    payback_period = (
        np.argmax(cumulative_cf >= 0) + 
        (cumulative_cf[np.argmax(cumulative_cf >= 0) - 1] * -1) / cf_values[np.argmax(cumulative_cf >= 0)] 
    )
    if payback_period <= 0 or np.argmax(cumulative_cf >= 0) == 0: # Trường hợp dự án không có lãi
        pp = 'Không hoàn vốn'
    else:
        pp = f"{payback_period:.2f} năm"
        
    # **DPP (Thời gian hoàn vốn có chiết khấu)**
    df_cf['Giá Trị Hiện Tại (PV)'] = df_cf['Dòng Tiền (FCF)'] / (1 + WACC)**years
    cumulative_pv = np.cumsum(df_cf['Giá Trị Hiện Tại (PV)'].values)
    
    # Lấy giá trị hiện tại của vốn đầu tư (thường là Vốn đầu tư, vì năm 0)
    # Tìm năm mà tổng PV tích lũy chuyển từ âm sang dương
    discounted_payback_period = (
        np.argmax(cumulative_pv >= 0) + 
        (cumulative_pv[np.argmax(cumulative_pv >= 0) - 1] * -1) / df_cf['Giá Trị Hiện Tại (PV)'].values[np.argmax(cumulative_pv >= 0)]
    )
    
    if discounted_payback_period <= 0 or np.argmax(cumulative_pv >= 0) == 0:
        dpp = 'Không hoàn vốn'
    else:
        dpp = f"{discounted_payback_period:.2f} năm"


    metrics = {
        "NPV": f"{npv:,.0f}",
        "IRR": f"{irr*100:.2f}%" if not np.isnan(irr) else "Không tính được",
        "PP": pp,
        "DPP": dpp,
        "WACC": f"{WACC*100:.2f}%",
        "Dòng đời dự án": f"{T} năm"
    }

    return df_cf, metrics

# --- Hàm AI - Phân tích (Yêu cầu 4) ---
def get_ai_project_analysis(metrics, api_key):
    """Gửi các chỉ số đánh giá dự án đến Gemini và nhận nhận xét."""
    if not client:
        return "Thiếu Khóa API. Vui lòng cấu hình Khóa 'GEMINI_API_KEY'."

    try:
        
        prompt = f"""
        Bạn là một chuyên gia thẩm định dự án đầu tư. Dựa trên các chỉ số hiệu quả dự án sau, hãy đưa ra một đánh giá khách quan, chuyên sâu, và ngắn gọn (khoảng 3-5 đoạn) về tính khả thi và rủi ro của dự án. 
        Đánh giá phải tập trung vào:
        1. **Khả năng sinh lời:** Nhận xét về NPV và IRR so với WACC. 
        2. **Tính thanh khoản:** Nhận xét về thời gian hoàn vốn (PP và DPP).
        3. **Khuyến nghị:** Dự án có nên được chấp nhận hay không (Dựa trên NPV > 0 và IRR > WACC).

        Các chỉ số dự án:
        {metrics}
        """

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )
        return response.text

    except APIError as e:
        return f"Lỗi gọi Gemini API: Vui lòng kiểm tra Khóa API hoặc giới hạn sử dụng. Chi tiết lỗi: {e}"
    except Exception as e:
        return f"Đã xảy ra lỗi không xác định: {e}"

# ==============================================================================
# --- Giao diện Người dùng Streamlit ---
# ==============================================================================

uploaded_file = st.file_uploader(
    "1. Tải file Word (.docx) chứa Phương án Kinh doanh/Dự án Đầu tư",
    type=['docx']
)

if uploaded_file is not None:
    
    # Đọc nội dung file
    file_bytes = uploaded_file.read()
    
    # Yêu cầu 1: Nút bấm để trích xuất dữ liệu
    if st.button("Trích xuất Dữ liệu & Phân tích Dự án 🤖", type="primary", disabled=not GEMINI_API_KEY):
        
        # 1. Trích xuất Dữ liệu (Yêu cầu 1)
        st.subheader("1. Thông số Dự án được AI Trích xuất")
        extraction_result = extract_project_data(file_bytes, uploaded_file.name)
        
        if "error" in extraction_result:
            st.error(extraction_result["error"])
        else:
            data_extracted = extraction_result
            st.json(data_extracted)
            
            # Kiểm tra xem dữ liệu có hợp lệ để tính toán không
            if data_extracted.get("dòng_đời_dự_án", 0) <= 0 or data_extracted.get("wacc", 0) <= 0:
                st.warning("Các thông số 'dòng đời dự án' và 'wacc' phải lớn hơn 0 để tiến hành tính toán.")
            else:
                
                # 2. Xây dựng Bảng Dòng tiền (Yêu cầu 2) & Tính toán Chỉ số (Yêu cầu 3)
                df_cashflow, project_metrics = calculate_project_metrics(data_extracted)

                st.divider()

                # Hiển thị Bảng Dòng tiền
                st.subheader("2. Bảng Dòng Tiền Dự Án (Cash Flow Table)")
                st.dataframe(df_cashflow.style.format({
                    'Vốn Đầu Tư (I)': '{:,.0f}',
                    'Doanh Thu (R)': '{:,.0f}',
                    'Chi Phí (OPX)': '{:,.0f}',
                    'Lợi Nhuận Trước Thuế (EBT)': '{:,.0f}',
                    'Thuế (Tax)': '{:,.0f}',
                    'Dòng Tiền Thuần (OCF)': '{:,.0f}',
                    'Dòng Tiền (FCF)': '{:,.0f}',
                    'Giá Trị Hiện Tại (PV)': '{:,.0f}',
                }), use_container_width=True)
                
                # Hiển thị các Chỉ số Đánh giá
                st.divider()
                st.subheader("3. Các Chỉ số Đánh giá Hiệu quả Dự án")
                
                col1, col2, col3, col4, col5 = st.columns(5)
                
                with col1:
                    st.metric(label="NPV (Giá trị hiện tại ròng)", value=project_metrics['NPV'])
                with col2:
                    st.metric(label="IRR (Tỷ suất sinh lời nội bộ)", value=project_metrics['IRR'])
                with col3:
                    st.metric(label="WACC (Tỷ lệ chiết khấu)", value=project_metrics['WACC'])
                with col4:
                    st.metric(label="PP (Thời gian hoàn vốn)", value=project_metrics['PP'])
                with col5:
                    st.metric(label="DPP (Thời gian hoàn vốn chiết khấu)", value=project_metrics['DPP'])
                
                st.divider()

                # 4. Chức năng Phân tích AI (Yêu cầu 4)
                st.subheader("4. Phân tích & Đánh giá Dự án từ AI")
                with st.spinner('Đang gửi dữ liệu và chờ Gemini phân tích...'):
                    ai_result = get_ai_project_analysis(project_metrics, GEMINI_API_KEY)
                    st.markdown("**Kết quả Phân tích từ Gemini AI:**")
                    st.info(ai_result)

else:
    st.info("💡 Bắt đầu bằng cách tải lên file Word Phương án Kinh doanh để AI trích xuất dữ liệu.")
