export default function Footer() {
  return (
    <footer className="site-footer">
      <div className="footer-row">
        <span className="mono footer-brand">CRYOLUNAR&nbsp;AI</span>
        <span className="footer-sub">Bharatiya Antariksh Hackathon 2026 · Bennett University</span>
      </div>
      <div className="footer-row footer-team">
        <span>Maligi Yashika — ML Architecture &amp; Pipeline</span>
        <span>·</span>
        <span>V S Santhosh — SAR Processing</span>
        <span>·</span>
        <span>Shagun Gaur — GIS &amp; Reporting</span>
      </div>
      <div className="mono footer-data">
        Data: Chandrayaan-2 DFSAR (ISRO PRADAN) + OHRC + NASA LOLA DEM
      </div>
    </footer>
  );
}
