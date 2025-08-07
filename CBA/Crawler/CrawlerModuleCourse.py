# 定义获取课程类别的url
import csv
import json

import requests


courseUrl = "https://www.icourse163.org/web/j/channelBean.getCustomCourseModuleVo.rpc?csrfKey=fcf6c4408d654de2807b42a75030c599"
# 请求头
headers = {
    "authority": "www.icourse163.org",
    "Accept": "*/*",
    "Accept-Encoding": "gzip, deflate, br",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Cache-Control": "no-cache",
    "Content-Length": "174",
    "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
    "Cookie": 'EDUWEBDEVICE=15f25eabe05e4c3691329012ed8f4140; WM_TID=HhXjeAnVKF9EFAQVFBODcgRK4%2Fr5owNh; __yadk_uid=QHAhytHaYzmL3b95vU3vbqTnD6YpeW1P; MOOC_PRIVACY_INFO_APPROVED=true; hasVolume=true; videoVolume=1; videoRate=1; hb_MA-A976-948FFA05E931_source=ntp.msn.cn; NTES_YD_PASSPORT=FNGmnZnnUxXCa_hfC4jB.tkP4pbOkMw15B3JQsPnizm315ST1ltocJvHOKv.kytmnUtRbq8X8EzGLuNrx1TuwoQzJ31oY8Eifx7spYbgpXbMK3BybvBMgXLp3owNsQp0rD2JXOtIB4gn5tgVbr6VN5OIcdGkGCK543Jod6lpoChdNj6ZiznkcvAQjImz4gmleHG7.D.Bn1sjzPPg3OFSYjCWV; NTESSTUDYSI=fcf6c4408d654de2807b42a75030c599; STUDY_INFO="yd.d70ab5f6f77841538@163.com|8|1150407401|1743573903800"; STUDY_SESS="5GgWJW0OjAiTdiduA1dqm1JUum38HT5mnqWRV4lbB27jn+uAWYXNeA2YP5aVRXVZ8holw4CNrAoHCAbQDNzkjgPnIP2BsWKXGNzjgd4EDHtq7lhmo0Gj/KS3OaHQa2gEPzc6+RV/Crf9Cfz3e9ixSJsj2wfttgFpZe5ZyYuTiskLhur2Nm2wEb9HcEikV+3FTI8+lZKyHhiycNQo+g+/oA=="; STUDY_PERSIST="JJUc8P5Uf3gVYGa7EcrBzvlLrFsACfvMQrTg2y1IbKpcazMjRkQsGA6NdaigAqxKHHnHvBcJRlr2tBNJYuAO22t/Y900qVxzh0l9+euYPLEaVR+e0r2x8w69xZO7tuDHBwkVPOXXVoy+0EXowCqvPQvEHTPY0PlrE9WhEtZkPG5yGFYmu6zE6nqqPFIteAqZwt5OXNSm+yzSP8VPIyVAdA9w5FhwkDazhJegl8wVHafZgpjCC7Iso4RP9U87vJE8LtaQzUT1ovP2MqtW5+L3Hw+PvH8+tZRDonbf7gEH7JU="; NETEASE_WDA_UID=1150407401#|#1543716877602; Hm_lvt_77dc9a9d49448cf5e629e5bebaa5500b=1742867317,1742952318,1743251300,1743573905; HMACCOUNT=D42D6D3665947AE7; WM_NI=hboWVaDtYBAok8eejVCvqO3Tc4ZImIqWPjz57SVgkHTrJNTYt9rCKGne141NIvEqjS9Jf4DJIzphc0mG7PoMp95BA8JPOve2FLLuv9vxSlSMGbBhumGGmrHAb5q8njbcNFQ%3D; WM_NIKE=9ca17ae2e6ffcda170e2e6ee83d03a93aa8f98b861989a8aa6d45a869a9e82c269edeca6b6f77db698a0b2c72af0fea7c3b92aacbea1b8d56b88ac97a3c465a9e8ab86e95e81aabfb0b260a1ec96aaf043b389a08bf93ff58d9a88ea4498ae86afd753b8e7bea4ca4daebbffd5b4468baa8b92e959fb96aad5c7428ba6c089e23caf99f9b1ee47b4e7fba3c4348a908197e83a86948496f533b6a89d8dd24785be8e89f8678599a393cb4ba2ebbfd9ed62a2bd82a7d437e2a3; Hm_lpvt_77dc9a9d49448cf5e629e5bebaa5500b=1743573928',
    "Edu-Script-Token": "fcf6c4408d654de2807b42a75030c599",
    "Origin": "https://www.icourse163.org",
    "Pragma": "no-cache",
    "Referer": "https://www.icourse163.org/channel",
    "Sec-Ch-Ua": '"Chromium";v="134", "Not:A-Brand";v="24", "Microsoft Edge";v="134"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": "Windows",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-origin",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36"
}
with open('excellent_course_data2.csv', 'w', newline='', encoding='utf-8') as csvfile2:

    # 表头
    fields = ['id', 'name', 'teacherId','teacherName','schoolId','schoolName', 'channelId']
    #写文件
    writer = csv.writer(csvfile2)
    # 写入表头
    writer.writerow(fields)

    courseNum = 0


    data ={"moduleId":str(1011039)
           }

    try:
        # 发送请求
        response = requests.post(courseUrl, data=data ,headers=headers)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"请求失败: {e}")
        exit()

    # 接收所有类别的数据
    parsed_data = json.loads(response.text)
    print(parsed_data)
    # 将数据转为utf-8模式
    for key, value in parsed_data.items():
        if isinstance(value, str):
            parsed_data[key] = value.encode('utf-8').decode('unicode-escape')

    # 遍历类别的课程数据
    for item in parsed_data['result']['courses']:
        # 获取课程数据
        courseInfo = item['mocCourseBaseCardVo']
        #这个判断courseInfo是否有信息，在空的时候可能会出现下表异常
        if courseInfo:
            wrow = [courseInfo[field] for field in fields[:-1]]
            wrow.append(str(2001))
            print(wrow)
            writer.writerow(wrow)
            courseNum += 1

    print(f'一共扫描了{courseNum}门课程')