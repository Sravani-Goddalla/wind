import { Component, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { HttpClient, HttpClientModule } from '@angular/common/http';
import { FormsModule } from '@angular/forms';

@Component({
  selector: 'app-results',
  standalone: true,
  imports: [CommonModule, HttpClientModule, FormsModule],
  templateUrl: './results.component.html',
  styleUrls: ['./results.component.scss']
})
export class ResultsComponent implements OnInit {
  allResults: any[] = [];
  supervisorsList: any[] = [];
  hasData = false;

  // ---------- Report Issue ----------
  showReportModal = false;
  selectedSession = '';
  reportReason = '';

  // ---------- Tag Supervisor ----------
  showSupervisorModal = false;
  supervisorName = '';
  supervisorComment = '';

  private apiUrl = 'http://localhost:5000';

  constructor(private http: HttpClient) {}

  ngOnInit(): void {
    this.loadAllResults();
    this.loadSupervisors();
  }

  // ---------- Load Results ----------
  loadAllResults() {
    this.http.get<any[]>(`${this.apiUrl}/all_results`).subscribe({
      next: (data) => {
        this.allResults = data;
        this.hasData = data.length > 0;
      },
      error: (err) => console.error('Error loading results:', err)
    });
  }

  // ---------- Load Supervisors ----------
  loadSupervisors() {
    this.http.get<any[]>(`${this.apiUrl}/get_supervisors`).subscribe({
      next: (data) => {
        this.supervisorsList = data;
      },
      error: (err) => console.error('Error loading supervisors:', err)
    });
  }

  // ---------- Utility ----------
  getImageUrl(relPath: string): string {
    return relPath ? `${this.apiUrl}/${relPath.replace(/\\/g, '/')}` : '';
  }

  getSupervisorsForSession(sessionId: string): any[] {
    return this.supervisorsList.filter(s => s.session_id === sessionId);
  }

  // ---------- PDF ----------
  downloadPDF(sessionId: string) {
    const selected = this.allResults.find(r => r.session_id === sessionId);
    if (selected?.output_paths?.pdf_report_rel) {
      const pdfUrl = `${this.apiUrl}/${selected.output_paths.pdf_report_rel}`;
      window.open(pdfUrl, '_blank');
    } else {
      alert('PDF not available for this session');
    }
  }

  // ---------- Report Issue ----------
  openReportModal(sessionId: string) {
    this.selectedSession = sessionId;
    this.showReportModal = true;
  }

  closeReportModal() {
    this.showReportModal = false;
    this.reportReason = '';
  }

  submitReport() {
    const formData = new FormData();
    formData.append('session_id', this.selectedSession);
    formData.append('reason', this.reportReason);

    this.http.post(`${this.apiUrl}/report_issue`, formData).subscribe({
      next: () => {
        alert('Issue reported successfully');
        this.loadAllResults();
        this.closeReportModal();
      },
      error: (err) => console.error('Error reporting issue:', err)
    });
  }

  // ---------- Tag Supervisor ----------
  openSupervisorModal(sessionId: string) {
    this.selectedSession = sessionId;
    this.showSupervisorModal = true;
  }

  closeSupervisorModal() {
    this.showSupervisorModal = false;
    this.supervisorName = '';
    this.supervisorComment = '';
  }

  submitSupervisor() {
    if (!this.supervisorName.trim()) {
      alert('Please enter a supervisor name.');
      return;
    }

    const formData = new FormData();
    formData.append('session_id', this.selectedSession);
    formData.append('supervisor', this.supervisorName);
    formData.append('comment', this.supervisorComment);

    this.http.post(`${this.apiUrl}/tag_supervisor`, formData).subscribe({
      next: (res: any) => {
        alert(res.message || 'Supervisor tagged successfully');
        this.loadSupervisors(); // ✅ Refresh supervisor list immediately
        this.closeSupervisorModal();
      },
      error: (err) => {
        console.error('Error tagging supervisor:', err);
        alert('Failed to tag supervisor. Please try again.');
      }
    });
  }
}
